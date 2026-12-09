"""Ground-state positronium rate from measured spin interval, avoiding dimensional input masses."""

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PI = math.pi
ZETA_THREE = 1.2020569031595942854


def matching(alpha, q):
    x, lna, ln2 = alpha / PI, math.log(alpha), math.log(2)
    h1 = -x * (32/21 + 6/7*ln2)
    h2 = -5/14*alpha**2*lna + x**2 * (
        1367/378 - 5197/2016*PI**2 + (6/7 + 221/84*PI**2)*ln2 - 159/56*ZETA_THREE)
    h3 = x**3 * (-1.5*PI**2*lna**2 + (-62/15 + 68/7*ln2)*PI**2*lna
                 + q["D_HFS_single_virtual_gamma"][0])
    a1 = (PI**2/4 - 5) * x
    a2 = -2*alpha**2*lna + q["B_2gamma"][0]*x**2
    c = -PI**2/2 + 10*ln2 + 533/90
    a3 = alpha**3/PI * (-1.5*lna**2 + c*lna)
    b4 = q["B_4gamma"][0]*x**2
    b4r = b4*(1 - q["four_gamma_relative_1loop"][0]*x)
    return [
        ("tree", 1.0, 1.0, 0.0),
        ("one_loop", 1+h1, 1+a1, 0.0),
        ("through_second", 1+h1+h2, 1+a1+a2, b4),
        ("specified_third", 1+h1+h2+h3, 1+a1+a2+a3, b4r)]


def transfer(alpha, h, two, four):
    return 2*PI*(6*alpha/7)*(two + four)/h


def tidy(item):
    if isinstance(item, dict):
        return {k: tidy(v) for k, v in item.items()}
    if isinstance(item, list):
        return [tidy(v) for v in item]
    return float(f"{item:.12g}") if isinstance(item, float) else item


def run():
    raw = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    inv_alpha, sig_inv_alpha = raw["alpha_inverse_Rb"]
    alpha = 1/inv_alpha
    stages = matching(alpha, raw["QED"])
    out = {}
    for stage, h, two, four in stages:
        k = transfer(alpha, h, two, four)
        out[stage] = {"HFS_matching": h, "two_photon_matching": two,
                      "four_photon_matching": four, "rate_per_ns_per_GHz": k,
                      "using_Ishida_per_ns": k * raw["HFS_frequencies_GHz"]["Ishida_Zeeman"]["value"]}
    _, h, two, four = stages[-1]
    scale = transfer(alpha, h, two, four)
    rates = {}
    for name, f in raw["HFS_frequencies_GHz"].items():
        gv = f["value"] * scale
        low, high = [scale*math.hypot(w, f["systematic"]) for w in f["stat_low_high"]]
        rates[name] = {"total_per_ns": gv, "partial_two_per_ns": gv*two/(two+four),
                       "partial_four_per_ns": gv*four/(two+four),
                       "input_frequency_widths_low_high": [low, high],
                       "lifetime_ps": 1000/gv, "lifetime_ps_interval_frequency_only": [
                           1000/(gv + high), 1000/(gv - low)]}
    fg = raw["HFS_frequencies_GHz"]["Ishida_Zeeman"]["value"]
    rate = rates["Ishida_Zeeman"]["total_per_ns"]
    mich, sm = raw["holdout_rates_per_ns"]["Michigan_field_mixing"]
    direct = raw["holdout_rates_per_ns"]["Miyazaki_direct"]

    def compare(name, obs, err_to_prediction):
        pred = rates[name]
        diff = obs - pred["total_per_ns"]
        width_to_observation = pred["input_frequency_widths_low_high"][int(diff > 0)]
        return {"difference_per_ns": diff,
                "signed_combined_widths_if_independent": diff/math.hypot(err_to_prediction, width_to_observation)}

    fwidth = (rate + raw["oPs_rate_per_ns_for_line_shape"])/(2*PI)
    offsets = [abs(f - fg) for f in raw["independent_direct_linewidth_operating_frequencies_GHz"]]
    rate_sig_alpha = []
    for inv in (inv_alpha - sig_inv_alpha, inv_alpha + sig_inv_alpha):
        _, hc, tc, fc = matching(1/inv, raw["QED"])[-1]
        rate_sig_alpha.append(transfer(1/inv, hc, tc, fc)*fg)
    alpha_cs = 1/raw["alpha_inverse_Cs_alternative"]
    _, hc, tc, fc = matching(alpha_cs, raw["QED"])[-1]
    step = 1e-5
    variable_alpha = []
    for shift in [-step, step]:
        varied = alpha * math.exp(shift)
        _, h_shift, two_shift, four_shift = matching(varied, raw["QED"])[-1]
        variable_alpha.append([varied**4 * h_shift, varied**5 * (two_shift + four_shift)])
    k_h, k_g = [
        math.log(variable_alpha[1][i]/variable_alpha[0][i])/(2*step)
        for i in [0, 1]]
    tree = out["tree"]["using_Ishida_per_ns"]
    assert 7.98 < rate < 8.0 and out["specified_third"]["HFS_matching"] < 1
    assert math.isclose(1000/fg/scale, 1000/rate)
    assert 1e-6 < four/(two+four) < 2e-6
    return tidy({
        "ratios_by_truncation": out, "calibrator_predictions": rates,
        "four_over_total": four/(two+four),
        "fixed_electron_mass_alpha_log_sensitivities": {"HFS": k_h, "rate": k_g, "ratio": k_g-k_h},
        "michigan_given_direct_center": compare("Miyazaki_direct", mich, sm),
        "michigan_given_zeeman_conditional": compare("Ishida_Zeeman", mich, sm),
        "direct_width_given_independent_optical": compare(
            "Cassidy_optical", direct["value"], math.hypot(direct["stat_low_high"][0], direct["systematic"])),
        "michigan_minus_tree_given_zeeman_conditional": mich - tree,
        "michigan_vs_precision_fractional_residual_ppm": (mich/rate-1)*1e6,
        "uncertainty_sensitivities_per_ns_using_Ishida": {
            "alpha_width": abs(rate_sig_alpha[1]-rate_sig_alpha[0])/2,
            "switch_from_Rb_to_Cs_recoil": transfer(alpha_cs, hc, tc, fc)*fg - rate,
            "one_unit_unincluded_D_two": rate*(alpha/PI)**3/(two+four),
            "one_unit_unincluded_D_HFS": -rate*(alpha/PI)**3/h,
            "illustrative_historical_HFS_truncation_scale": scale*raw["QED"]["published_hfs_truncation_estimate_GHz"],
            "width_fed_back_via_Zeeman_below": rate*raw["HFS_frequencies_GHz"]["Ishida_Zeeman"]["pPs_width_systematic_ppm_below"]*1e-6},
        "calibrated_vacuum_weak_drive_line": {
            "FWHM_GHz_including_triplet": fwidth,
            "operating_frequencies_GHz": raw["independent_direct_linewidth_operating_frequencies_GHz"],
            "cross_sections_relative_to_exact_center": [1/(1+(2*d/fwidth)**2) for d in offsets]}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    output = HERE / "results.json"
    result = run()
    if args.check:
        if json.loads(output.read_text(encoding="utf-8")) != result:
            raise SystemExit("3258 saved results differ")
        print("3258 main check passed")
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
