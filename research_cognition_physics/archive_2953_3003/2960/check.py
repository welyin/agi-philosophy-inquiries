"""Printed QPC increments, temperature-independent bound, and finite-RC heat currents."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def fields(n, hot, cold, ec, k, h, intervals=4096):
    # Common physical integration energy k*T*dx for each equilibrium energy flux.
    x = np.linspace(0.0, 56.0, intervals + 1)
    bose = np.ones_like(x)
    bose[1:] = x[1:] / np.expm1(x[1:])
    def charge(T):
        transmission = x**2 / (x**2 + (n * ec / (math.pi * T))**2)
        s = transmission * bose
        return (56.0 / (3 * intervals) * (s[0] + s[-1] + 4 * sum(s[1:-1:2])
                                           + 2 * sum(s[2:-1:2])) * (k*T)**2 / h * 1e15)
    unit = math.pi**2 * k**2 / (6*h) * (hot**2 - cold**2) * 1e15
    net_charge = charge(hot) - charge(cold)
    return (n - 1) * unit + net_charge, net_charge, unit


def compute(inp):
    exp13 = inp["sources"]["incremental"]
    exp18 = inp["sources"]["floating"]
    k, h, e = [inp["constants"][key] for key in ("k", "h", "e")]
    numbers = []
    for field in ("filling3", "filling4"):
        row = exp13[field]
        numbers.extend(zip(row["N"], row["alpha"]))
    mean = sum(abs(a) for _, a in numbers) / sum(abs(n - 4) for n, _ in numbers)
    training = sum(abs(a) for a in exp13["filling3"]["alpha"]) / 3
    observed3, observed6 = -exp13["filling4"]["alpha"][1], exp13["filling4"]["alpha"][3]
    ratio_max = 1 / (2 - (6 - 4) / (6 + 4))
    ratio = observed3 / observed6
    absolute_threshold = (observed3 - ratio_max * observed6) / (1 + ratio_max)
    fractional_threshold = (ratio - ratio_max) / (ratio + ratio_max)
    ec = exp18["Coulomb_diamond_Ec_over_kB_K_approx"]
    cold = exp18["reference_bath_mK"] / 1000
    def total(n, T, t):
        return fields(n, T, cold, ec, k, h, intervals=t)[0]
    points = {}
    for temp in inp["bounded_forecast"]["central_hot_mK"]:
        hot = temp / 1000
        all_modes = [fields(n, hot, cold, ec, k, h) for n in (2, 3, 4, 5)]
        unit = all_modes[0][2]
        assert max(abs(total(n, hot, 2048) - val[0]) for n, val in zip((2, 3, 4, 5), all_modes)) < 2e-9
        points[str(temp)] = {"electronic_heat_fW_N2_to_5": [v[0] for v in all_modes],
            "relative_N2_minus_N4": (all_modes[0][0] - all_modes[2][0]) / unit,
            "above_independent_minus_two_fW": all_modes[0][1] - all_modes[2][1]}
    band = inp["bounded_forecast"]
    tl, th = np.array(band["hot_mK"]) / 1000
    cl, ch = np.array(band["bath_mK"]) / 1000
    el, eh = band["Ec_over_kB_K"]
    # Each charge-current difference is increasing in hot T, decreasing in cold T
    # and in EC at fixed endpoints (positive derivative of Bose occupation).
    def charge_box(n):
        return [fields(n, tl, ch, eh, k, h)[1], fields(n, th, cl, el, k, h)[1]]
    c2, c4 = charge_box(2), charge_box(4)
    margin = [c2[0] - c4[1], c2[1] - c4[0]]
    assert margin[0] > 0
    T = cold + exp18["reported_excess_T_mK_approx"] / 1000
    q, _, quantum = fields(2, T, cold, ec, k, h)
    phonons = exp18["phonon_fit_W_Kpower"] * (T**exp18["phonon_fit_exponent"] - cold**exp18["phonon_fit_exponent"]) * 1e15
    assert all(-2 < point["relative_N2_minus_N4"] < -5/3 for point in points.values())
    return {
        "published_S1_incremental_weighted_mean_reconstructed": mean,
        "nu3_only_calibration": training,
        "nu4_N6_heldout_observed_and_predicted_from_nu3": [observed6, 2*training],
        "nu4_N6_pred_from_constants": 2.,
        "nu4_closing3_over_opening6": {"central": ratio, "universal_upper": ratio_max,
            "min_common_absolute_halfwidth_at_any_gain": absolute_threshold,
            "min_common_relative_halfwidth_at_any_gain": fractional_threshold},
        "diamond_capacitance_fF": e**2 / (2 * ec * k) * 1e15,
        "qpc_Gp_over_e2_h": [a*(b+c)/(a+b+c) for a,b,c in exp18["gate_channels"]],
        "finite_RC_at_bath_8p07mK": points,
        "fW_holdout_above_independent_minus_two_all_box": list(map(float,margin)),
        "third_N2_layout_at_printed_offset_fW": {"finite_RC_electrons": q, "phonon_fit": phonons,
          "combined": q + phonons, "independent_two_plus_phonons": 2*quantum + phonons,
          "authors_approx_additional_power": exp18["published_unwanted_zero_bias_branch3_heat_fW_approx"]},
    }


def close(a,b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    out = HERE / "results.json"
    if args.write:
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        assert close(result, json.loads(out.read_bytes()))
        print("2960 table S1, charge-mode bound, island current and parasitic control checked")

