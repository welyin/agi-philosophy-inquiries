"""Hanford's two-tone force calibration, using published numerical tables only."""

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def absolute_kernel_area(nodes, coeffs):
    """Exact integral of the absolute piecewise-linear Peano kernel."""
    def kernel(x):
        return sum(c * max(0, f - x) for f, c in zip(nodes, coeffs))

    total = 0.0
    knots = sorted(set(nodes))
    for x, y in zip(knots, knots[1:]):
        a, b = kernel(x), kernel(y)
        if a * b >= 0:
            total += (y - x) * (abs(a) + abs(b)) / 2
        else:
            total += (y - x) * (a*a + b*b) / (2 * (abs(a) + abs(b)))
    return total


def windows(first, second, harmonic, log_target):
    i = harmonic - 1
    n1, p1 = first[i], first[i + 2]
    n2, p2 = second[i], second[i + 2]
    d1, d2 = p1 - n1, p2 - n2
    assert d1 > 0 > d2
    w = -d2 / (d1 - d2)
    common = w * d1
    assert abs(common + (1 - w) * d2) < 1e-15
    f, c = (p1, n1, p2, n2), (w, -w, 1 - w, -(1 - w))
    k = absolute_kernel_area(f, c)
    mid = sum(f) / 4
    # A locally quadratic transfer gives a lower bound for the worst curvature.
    signed_quadratic = sum(coef * (nu - mid)**2 / 2 for nu, coef in zip(f, c))
    assert abs(signed_quadratic) <= k + 1e-13
    mean_delta = (d1 + d2) / 2
    return {
        "rows": [first[-2], second[-2]], "harmonic": harmonic,
        "deltas_Hz": [d1, d2], "equal_weight_slope_lever_Hz": mean_delta,
        "w_first": w, "drift_lever_Hz": common, "curvature_lever_Hz2": k,
        "common_slope_for_0p5pct_equal_weights_per_Hz": log_target / abs(mean_delta),
        "curvature_needed_for_0p5pct_weighted_per_Hz2": log_target / k,
        "slope_drift_needed_for_0p5pct_weighted_per_Hz": log_target / common
    }


def spots(force, torque, phase):
    # The published phase is torque against total at the original spot.
    total = torque * math.cos(phase) + math.sqrt(force**2 - (torque*math.sin(phase))**2)
    projection = total * torque * math.cos(phase) - torque**2
    def power(s):
        return force**2 + 2 * s * projection + (s * torque)**2
    assert math.isclose(power(1), total**2)
    blind = power(-1) - 3*power(0) + 3*power(1)
    assert math.isclose(blind, power(2))
    return {
        "opposite_over_original_amplitude": math.sqrt(power(-1) / power(1)),
        "power_odd_contrast": (power(1) - power(-1)) / (power(1) + power(-1)),
        "predicted_equivalent_force_pN_at_s_minus1_0_1_2": [math.sqrt(power(s)) for s in (-1,0,1,2)]
    }


def run(d):
    table = d["injections"]
    assert len(table) == 8 and all(row[-1] - row[-2] == 1800 for row in table)
    target = math.log1p(d["comparison_fraction"])
    pairs = [windows(a, b, h, target) for a, b in zip(table[::2], table[1::2]) for h in (2,3)]
    p = d["PCal_separate_dates"]
    train, test = p["training_2020_02_03"], p["holdout_2020_03_02"]
    sigma = math.hypot(train["fractional_stat_error"], test["fractional_stat_error"])
    log_diff = math.log(test["chi"] / train["chi"])
    q = d["table2_X"]
    spot = []
    for f, e, t, a, phi in zip(q["force_pN"], q["force_sigma_pN"], q["torque_force_pN"],
                                q["torque_force_sigma_pN"], q["phase_torque_vs_total_rad"]):
        nominal = spots(f, t, phi)
        corners = [spots(f + df, t + dt, phi)["opposite_over_original_amplitude"]
                   for df in (-e, e) for dt in (-a, a)]
        nominal["corner_range_opposite_over_original"] = [min(corners),max(corners)]
        spot.append(nominal)
    return {"swap_windows": pairs, "O3_PCal_feb_to_march": {
        "log_residual": log_diff, "independent_stat_log_sigma_first_order": sigma,
        "residual_over_stat_sigma": log_diff / sigma,
        "identical_end_factor_shared_slope_estimate_per_Hz": -log_diff / (2 * 0.1),
        "identical_end_factor_slope_stat_sigma_per_Hz": sigma / (2 * 0.1)
    }, "new_spot_design": spot}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    # Rounded on serialization to make transcendental and platform differences immaterial.
    def tidy(a):
        if isinstance(a, dict):
            return {k: tidy(v) for k, v in a.items()}
        if isinstance(a, list):
            return [tidy(v) for v in a]
        return float(format(a, ".10g")) if isinstance(a, float) else a
    value = tidy(run(data))
    target = HERE / "results.json"
    if args.check:
        if json.loads(target.read_text(encoding="utf-8")) != value:
            raise SystemExit("results differ")
        print("OK: 8 swapped-frequency tests, 1 withheld dual-PCal exposure, 2 angular controls")
    else:
        target.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
