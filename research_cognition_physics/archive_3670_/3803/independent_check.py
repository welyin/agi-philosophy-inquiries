"""Primary Wang counts and a matched conditional-odds test at an unmeasured joint setting."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def logistic(x):
    return 1 / (1 + math.exp(-x))


def counts(x, d, pars):
    def lower(v, source):
        width, center = pars[source]
        return logistic((center - v) / width)
    a = lower(x + d, "lower")
    b = lower(x + d, "upper")
    c = lower(x - d, "lower")
    z = c * b / (a + (c - a) * b)
    ll = a * z
    uu = (1 - c) * (1 - z)
    return np.array([ll, 1 - ll - uu, uu])


def weighted_odds(sync, delayed):
    hit = sync[1] * delayed[0]
    reverse = sync[0] * delayed[1]
    return hit / (hit + reverse), hit + reverse


def actual(table, x, shifts):
    readings = {}
    for key, shift in shifts.items():
        t = np.array(table["exp_col_dircoup_2e_" + key])
        axis = t[:, 0] * 1000 + shift
        readings[key] = np.array([np.interp(x, axis, t[:, k]) / 100 for k in (1, 2, 3, 4)])
    s, a = readings["interacting"], readings["non-interacting"]
    h, accept = weighted_odds(s, a)
    # Independent perturbations by one interpolated published std_error column.
    low = logistic(math.log((s[1] - s[3]) * (a[0] - a[3]) / ((s[0] + s[3]) * (a[1] + a[3]))))
    high = logistic(math.log((s[1] + s[3]) * (a[0] + a[3]) / ((s[0] - s[3]) * (a[1] - a[3]))))
    return {"interpolated_probabilities_LL_split_UU_and_reported_error":
            {key: list(row) for key, row in readings.items()},
            "matched_orientation_from_marginals": h, "nominal_accept_from_marginals": accept,
            "one_source_error_box": [low, high]}


def compute(config):
    cfg = config["design"]
    tables = read(HERE / config["single_and_fit_tables"])
    observed = read(HERE / config["pair_curves"])
    pref, pnew = cfg["P_reference_dBm"], cfg["P_new_dBm"]
    bref, bnew = cfg["B_reference_V"], cfg["B_new_V"]
    pars = {name: (width, center) for name, p, width, center, _ in tables["rf_single"]
            if p == cfg["single_template_dBm"]}
    dbar = {b: d for b, d, _, _, _ in tables["bar_delta"]}
    drf = next(d for p, d, _ in tables["rf_delta_curves"] if p == pref)
    onsite = (1.5 * (math.pi * cfg["beta_meV_nm"] / cfg["period_nm"]) ** (2/3)
              * cfg["sound_amplitude_meV"] ** (1/3))
    inter = cfg["beta_meV_nm"] / cfg["inter_distance_nm"]
    d_at_power = drf * (onsite * 10**((pnew-pref)/60) - inter) / (onsite - inter)
    hi = d_at_power + dbar[bnew] - dbar[bref]
    lo = hi + cfg["mixture_mV_per_V_dBm"] * (pnew - pref) * (bnew - bref)
    wmin, wmax = cfg["true_width_range_mV"]
    assert all(wmin < w < wmax for w, _ in pars.values())
    nuisance = cfg["within_pair_offset_error_mV"] / wmin + cfg["within_pair_log_relative_gain_error"]
    voltages = cfg["sample_detunings_mV"]
    samples = cfg["accepted_trial_pairs_per_voltage"]
    alpha = cfg["family_error_probability"]
    tail_factor = math.log(2 * len(voltages) / alpha)
    half = math.sqrt(tail_factor / (2 * samples))
    intervals = []
    for err in cfg["candidate_displacement_error_grid_mV"]:
        smaller = logistic((lo + err) / wmin + nuisance)
        larger = logistic((hi - err) / wmax - nuisance)
        gap = larger - smaller
        intervals.append({"displacement_halfwidth_mV": err, "low_model_upper": smaller,
                          "high_model_lower": larger, "gap": gap,
                          "accepted_per_voltage_for_disjoint_count_bands":
                              math.floor(2 * tail_factor / gap**2) + 1 if gap > 0 else None,
                          "planned_count_bands_disjoint": gap > 2 * half})
    design_rows = []
    measured_rows = []
    for x in voltages:
        base = counts(x, 0, pars)
        row = {"detuning_mV": x, "delayed_counts": list(base)}
        for name, d in [("additive", hi), ("mixed", lo)]:
            sync = counts(x, d, pars)
            h, accept = weighted_odds(sync, base)
            log_or = math.log(h / (1 - h))
            assert d / wmax < log_or < d / wmin
            row[name] = {"sync_counts": list(sync), "matched_orientation": h,
                         "accept_prob_pair": accept, "expected_pair_offers_for_target": samples / accept}
        design_rows.append(row)
        measured_rows.append({"detuning_mV": x, **actual(observed, x, config["old_axis_shifts_mV"])})
    # For two equal widths, any d change is exactly one split-class relative gain.
    equal = {key: (15.0, c) for key, (_, c) in pars.items()}
    errors = []
    for x in np.linspace(-45, 45, 91):
        p = counts(x, lo, equal)
        p[1] *= math.exp((hi - lo) / 15.0)
        errors.append(np.max(np.abs(p / p.sum() - counts(x, hi, equal))))
    assert max(errors) < 1e-12 and intervals[1]["planned_count_bands_disjoint"]
    return {"calibration": {"template_by_source_width_center_mV": {k: list(v) for k, v in pars.items()},
                             "effective_displacement_reference_RF_mV": drf,
                             "barrier_two_training_points_mV": [dbar[bref], dbar[bnew]],
                             "candidate_at_26dBm_before_barrier_shift_mV": d_at_power,
                             "additive_mV": hi, "mixed_mV": lo},
            "real_fig4_marginals_not_joint_control": measured_rows,
            "prospective_joint_control": design_rows, "prospective_precision": intervals,
            "log_odds_systematic_budget": nuisance, "joint_Hoeffding_halfwidth": half,
            "equal_width_contrast_gauge_max_error": float(max(errors))}


def normalize(v):
    if isinstance(v, dict):
        return {k: normalize(x) for k, x in v.items()}
    if isinstance(v, list):
        return [normalize(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return round(float(v), 12)
    return v


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = normalize(compute(read(HERE / "independent_inputs.json")))
    target = HERE / "independent_results.json"
    if check:
        if result != read(target):
            raise SystemExit("stored independent result differs")
        print("3803 independent verified")
    else:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
