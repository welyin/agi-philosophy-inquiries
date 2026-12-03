"""Reproduce the independent deuterium calibration and the two held-out SK bins."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def weighted(rows):
    invvar = [1 / row[5] ** 2 for row in rows]
    weights = [v / sum(invvar) for v in invvar]
    center = sum(w * row[4] for row, w in zip(rows, weights))
    return center, 1 / math.sqrt(sum(invvar)), weights


def predict(inputs):
    reactor, sno, sk = (inputs[k] for k in ("reactor", "sno", "sk"))
    rows = reactor["rows"]
    fit, stat, weights = weighted(rows)
    contributions = [row[5] * w for row, w in zip(rows, weights)]
    sites = sorted({row[0] for row in rows})
    site_sigmas = [sum(c for c, row in zip(contributions, rows) if row[0] == site)
                   for site in sites]
    training, train_err, _ = weighted([row for row in rows if row[0] != "Bugey"])
    ell, ell_err = reactor["published_adopted"]
    assert abs(ell - fit) < .05
    assert abs(ell_err - math.hypot(stat, reactor["theory_allowance"])) < .1

    def flux(row, coupling, sign=0):
        x, stat_lo, stat_hi, sys_lo, sys_hi, slope = row
        width = math.hypot(stat_lo, sys_lo) if sign < 0 else math.hypot(stat_hi, sys_hi)
        return (x + sign * width) / (1 + slope * (coupling - sno["reference_L_fm3"]))

    ref_flux = sk["reference_flux_8B_million"]
    n_e = 10 * 1e9 / sk["water_g_per_mol"] * sk["avogadro_per_mol"]
    phi_e, phi_active = (flux(sno[k], ell) for k in ("CC", "NC"))
    per_bin = []
    hep_max = sk["assumed_hep_max_relative"]
    for lo, hi, observed, se_lo, se_hi, baseline, hep, ratio, e_cross in sk["bins"]:
        def rate(coupling, sign=0):
            return baseline / ref_flux * ((1-ratio)*flux(sno["CC"], coupling, sign)
                                          + ratio*flux(sno["NC"], coupling, sign))
        native = rate(ell)
        old_fold = (phi_e + ratio*(phi_active-phi_e)) * 1e6 * n_e * sk["seconds_per_year"] * e_cross * 1e-44
        per_bin.append({
            "electron_total_energy_MeV": [lo, hi], "prediction_8B": native,
            "alternative_absolute_2001_fold": old_fold,
            "conditional_interval_8B": [rate(ell+ell_err, -1), rate(ell-ell_err, 1)],
            "central_with_hep_range": [native, native + hep_max*hep],
            "measurement_all_solar": observed, "measured_stat_window": [observed-se_lo, observed+se_hi],
            "L_zero_alternative_prediction_8B": rate(0),
        })
    low, high = sk["bins"]
    norm = low[5] / high[5]
    ratio_pred = norm * per_bin[1]["prediction_8B"] / per_bin[0]["prediction_8B"]
    ratio_observed = norm * high[2] / low[2]
    raw_stat_box = [norm*(high[2]-high[3])/(low[2]+low[4]),
                    norm*(high[2]+high[4])/(low[2]-low[3])]
    corrected_box = [norm*(high[2]-high[3]-hep_max*high[6])/(low[2]+low[4]),
                     norm*(high[2]+high[4])/(low[2]-low[3]-hep_max*low[6])]
    lo_phys = high[7] / low[7]
    assert lo_phys < ratio_pred < 1 and raw_stat_box[0] < ratio_pred < raw_stat_box[1]
    assert corrected_box[0] <= raw_stat_box[0] <= raw_stat_box[1] <= corrected_box[1]
    for item in per_bin:
        lo, hi = item["conditional_interval_8B"]
        assert lo < item["prediction_8B"] < hi and lo < item["measurement_all_solar"] < hi

    nuclear = inputs["A71"]
    bound = 4*math.sqrt(nuclear["neutrons_in_Ga"]*nuclear["protons_in_Ge"]/3)
    deficits = [v-bound for v in nuclear["certified_variation_lower"]]
    return {
        "reactor_fm3": {"fit": fit, "stat_independent": stat, "quadrature_theory": math.hypot(stat,3),
                        "max_stat_sd_same_site_arbitrary_correlation": math.hypot(*site_sigmas),
                        "max_stat_sd_all_six_arbitrary_correlation": sum(contributions),
                        "heldout_Bugey_prediction_fit_other_sites": [training, train_err],
                        "Bugey_CC_NC_measured_inferred_L": [[r[4],r[5]] for r in rows if r[0]=="Bugey"]},
        "SNO_flux_e_and_active_million": [phi_e, phi_active],
        "SK_bins_events_per_kt_year": per_bin,
        "normalized_high_over_low": {"8B_prediction": ratio_pred, "8B_positivity_range": [lo_phys, 1],
                                    "observed_including_hep": ratio_observed, "observed_stat_box": raw_stat_box,
                                    "stat_box_with_hedged_hep": corrected_box,
                                    "inverse_lever_for_reduced_bin_difference": 1/(low[7]-high[7])},
        "A71_conditional": {"1body_bound": bound, "additional_variation_required": deficits,
                            "if_only_2body_and_abs_L_le_9p1_pair_norm_in_fm_minus3":
                                [v/(ell+ell_err) for v in deficits]},
    }


def rounded(value):
    if isinstance(value, float):
        return round(value, 9)
    if isinstance(value, list):
        return [rounded(v) for v in value]
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(predict(json.loads((HERE/"inputs.json").read_text(encoding="utf8"))))
    serialized = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    target = HERE/"results.json"
    if args.check:
        if result != json.loads(target.read_text(encoding="utf8")):
            raise SystemExit("results.json differs")
        print("2169 OK", hashlib.sha256(serialized.encode()).hexdigest()[:12])
    else:
        target.write_text(serialized, encoding="utf8")
