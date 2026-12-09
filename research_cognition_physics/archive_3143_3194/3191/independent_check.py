"""Normalization-free NA7 bin test and JLab finite-momentum cross check."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).with_name("independent_results.json")
# Consecutive rows (top 11 from each column) of Amendolia et al., Table 2.
# In each triple: Q^2 in GeV^2, corrected |F|^2, statistical error in |F|^2.
LOW = np.array([
    (.015, .944, .007), (.017, .921, .006), (.019, .933, .006), (.021, .926, .006),
    (.023, .914, .007), (.025, .905, .007), (.027, .898, .008), (.029, .884, .008),
    (.031, .884, .009), (.033, .890, .009), (.035, .866, .010)])
HIGH = np.array([
    (.083, .757, .015), (.089, .715, .016), (.095, .724, .018), (.101, .680, .017),
    (.107, .696, .019), (.113, .688, .020), (.119, .676, .021), (.125, .665, .023),
    (.131, .651, .024), (.137, .646, .027), (.144, .616, .023)])
RHO = .77565


def window(table, rho):
    x, measure, stat = table.T
    u = rho ** 2
    undo_monopole = (1 + x / u) ** 2
    weight = 1 / (stat * undo_monopole) ** 2
    mean = lambda values: np.average(values, weights=weight)
    polynomial = np.array([1., mean(2*x/u), mean((x/u)**2)])
    return mean(measure * undo_monopole), 1/math.sqrt(sum(weight)), polynomial


def compare(rho):
    left, sigma_l, coefficients_l = window(LOW, rho)
    right, sigma_h, coefficients_h = window(HIGH, rho)
    ratio = right / left
    def curvature(constant):
        powers = np.array([1., constant, constant ** 2])
        return (coefficients_h @ powers) / (coefficients_l @ powers)
    polynomial = coefficients_h - ratio * coefficients_l
    roots = np.roots(polynomial[::-1])
    fitted_contact = next(root.real for root in roots if abs(root) < 1 and abs(root.imag) < 1e-10)
    assert np.isclose(curvature(fitted_contact), ratio)
    assert all(curvature(c) >= 1 - 1e-12 for c in np.linspace(0, .5, 101))
    return {"low_corrected": left, "high_corrected": right, "observed_ratio": ratio,
            "ratio_stat_linearized": ratio*math.hypot(sigma_h/right, sigma_l/left),
            "boundary_pull_stat_only": (right-left) / math.hypot(sigma_h, sigma_l),
            "ratio_equal_links": curvature(1/3), "contact_matching_central_shape": fitted_contact}


def f_at(x, rho, contact):
    return (rho**2 + contact*x)/(rho**2+x)


def compute():
    primary = compare(RHO)
    u = RHO**2
    # Conservative sum of the independent quoted mass offsets, not a joint interval.
    rho_box = [.77565-.00114, .77565+.00114]
    jlab = {}
    for x, measured, exp, model_down, model_up in [(1.60,.243,.012,.008,.019),
                                                    (2.45,.167,.010,.007,.013)]:
        c_from_data = lambda f: (f*(u+x)-u)/x
        upper = measured + exp + model_up
        jlab[str(x)] = {"measured_F": measured, "model_floor_F": f_at(x, RHO, 0),
                        "favorable_floor_from_rho_box": f_at(x, rho_box[0], 0),
                        "upper_F_one_width_sum": upper, "equal_links_F": f_at(x, RHO, 1/3),
                        "contact_from_central": c_from_data(measured),
                        "NA7_unrestricted_shape_extrapolation": f_at(x, RHO, primary["contact_matching_central_shape"]),
                        "mass_ceiling_GeV_at_upper_F_and_c0": math.sqrt(x*upper/(1-upper))}
    return {"number_of_NA7_bins_used": [len(LOW), len(HIGH)], "NA7_windows": primary,
            "NA7_ratio_varied_rho": [compare(m)["observed_ratio"] for m in rho_box],
            "JLab_Fpi2": jlab, "radius_squared_upper_fm2": 6 * .1973269804**2 / u,
            "NA7_reported_r2_pole_fm2": [.431,.010], "NA7_reported_r2_phase_fm2": [.439,.008]}


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 9)
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = rounded(compute())
    if args.check:
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != results:
            raise SystemExit("Independent results differ")
        print("PASS: NA7 two-window shape, timelike mass range and JLab Fpi-2 extraction")
    else:
        OUTPUT.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
