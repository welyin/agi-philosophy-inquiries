"""Measured thallium ring rate, real first-forbidden shape factors and two-energy holdout."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def calculate(p):
    ring = p["ring_report"]
    me, qbound = ring["electron_rest_keV"], ring["Q_bound_keV"]
    K = ring["corrected_weak_constant_s"]
    life = ring["days"] * 86400
    rate = math.log(2)/life
    f = math.pi/2*ring["K_wave_amplitude_squared"]*(qbound/me)**2
    ck = K/(life*f)
    assert abs(rate-ring["rest_rate_per_s"]) < 0.003*rate
    assert abs(ck-ring["quoted_C_K"]) < ring["quoted_C_K_error"]

    rows = np.array(p["zenodo_rows_time_h_raw_Tl_raw_Pb"])
    raw = rows[:, 2]/rows[:, 1]
    early, late = raw[rows[:, 0] < 0.01], raw[rows[:, 0] > 10]
    assert len(rows) == 17 and len(early) == 4 and len(late) == 2
    assert early.max() < late.min()
    gates = p["energy_inputs_keV"]
    wb = 1+(qbound-gates["K_ionization"])/me
    threshold = gates["neutral_ground_threshold"]+gates["excited_level"]
    wnu = 1-threshold/me
    D = wnu-(wb-1)
    # Use t=w/3 and V=xi'v+xi*w'. Both examples have identical bound amplitude.
    bamp = math.sqrt(ring["quoted_C_K"])
    models = [(bamp, 0), (wnu*bamp/D, -bamp/D)]
    shape = []
    for V, t in models:
        assert np.isclose((V+(wb-1)*t)**2, bamp**2)
        zeta = V+wnu*t
        # The interference term vanishes identically in both examples.
        assert abs(zeta*t) < 1e-14
        shape.append(zeta*zeta+t*t)
    assert np.isclose(shape[1]/shape[0], 1/D**2)

    poly = p["supplement_equation_10"]
    offset, slope, curve = np.array(poly["coefficients_times_1000"])*1e-3
    _, ds, dc = np.array(poly["published_widths_times_1000"])*1e-3
    pivot = poly["pivot_MeV"]
    lines = json.loads((HERE/p["chromium_line_groups_source"]).read_text(encoding="utf8"))
    low, high = np.array(lines["E_MeV_by_group"])
    def total(E):
        x = E-pivot
        return bamp**2 + offset + slope*x + curve*x**2
    def contrast(elo, ehi, s, c):
        return (ehi-elo)*(s+c*(ehi+elo-2*pivot))
    dcentral = [contrast(low[1], high[0], slope, curve),
                contrast(low[0], high[1], slope, curve)]
    drect = [contrast(low[1], high[0], slope-ds, curve-dc),
             contrast(low[0], high[1], slope+ds, curve+dc)]
    assert 0 < drect[0] <= dcentral[0] < dcentral[1] <= drect[1]
    assert np.allclose(dcentral, [total(high[0])-total(low[1]), total(high[1])-total(low[0])])
    solar_total = np.array(p["supplement_unoscillated_total_SNU"])
    solar_first = np.array(p["supplement_unoscillated_excited_SNU"])
    surv = np.array(p["supplement_solar_survival"])
    assert np.all((solar_first >= 0) & (solar_first <= solar_total))
    assert abs(solar_total @ surv - 92) < 1 and abs(solar_first @ surv - 77) < 1

    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple, np.ndarray)):
            return [clean(v) for v in obj]
        if isinstance(obj, (float, np.floating)):
            return float(format(obj, ".12g"))
        return obj

    return clean({"round": p["round"], "ring": {
        "half_life_to_rest_rate_per_s": rate, "fK_from_inputs": f,
        "CK_from_unrounded_fK": ck, "CK_from_rounded_fK": K/(life*ring["quoted_phase_space"]),
        "log10_ft_from_unrounded": math.log10(K/ck),
        "ground_branch_fraction": ring["ground_branch_estimate_per_s"]/rate,
        "raw_ratio_range_under_0p01h": [early.min(),early.max()],
        "raw_ratio_range_over_10h": [late.min(),late.max()]},
        "actual_first_excitation_threshold_keV": threshold,
        "rank_zero_real_formula_test": {"W0_bound": wb, "W0_capture": wnu, "D": D,
            "two_V_t_examples": models, "same_bound_CK": bamp**2,
            "different_continuum_Cnu": shape, "second_to_first_ratio": shape[1]/shape[0]},
        "Cr_source_design": {"energy_ranges_MeV": [low, high],
            "central_group_shape_bounds": [total(low), total(high)],
            "high_minus_low_central": dcentral, "high_minus_low_one_width_rectangle": drect,
            "high_over_low_central": [total(high[0])/total(low[1]),total(high[1])/total(low[0])]},
        "published_fold_rebuilt_from_rounded_component_rows": {
            "SNU_total": solar_total @ surv, "SNU_first_excitation": solar_first @ surv,
            "pp_fraction_first_from_supplement": solar_first[0]/solar_total[0],
            "B8_fraction_first_from_supplement": solar_first[6]/(solar_total[6]+solar_total[7]),
            "B8_fraction_GT_from_supplement": solar_total[7]/(solar_total[6]+solar_total[7])}})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    inputs = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    raw = (json.dumps(calculate(inputs), indent=2, allow_nan=False)+"\n").encode()
    target = HERE/"results.json"
    if args.check:
        if raw != target.read_bytes():
            raise SystemExit("2377 result mismatch")
    else:
        with target.open("xb") as out:
            out.write(raw)
    print("2377",hashlib.sha256(raw).hexdigest()[:12])
