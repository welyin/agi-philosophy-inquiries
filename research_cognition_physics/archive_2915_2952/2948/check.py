"""Predict untrained trapped-gas shape frequencies from center-of-mass calibration."""
from pathlib import Path
import argparse
import json
import math

import numpy as np


BASE = Path(__file__).resolve().parent


def split(f, eps):
    hi = (math.hypot(2, eps) + eps) / 2
    return f / hi, f * hi


def modes(axes, gamma):
    f = np.array(axes)
    symmetric = 2 * np.diag(f ** 2) + gamma * np.outer(f, f)
    return np.sqrt(np.linalg.eigvalsh(symmetric))


def row_result(row, common, model):
    fr, eps, measure = row["fr"], row["epsilon"], row["fc"]
    prediction_gamma = model["effective_polytropic_index"]
    fx, fy = split(fr, eps)
    fz = common["axial_hz"]
    pred = modes([fx, fy, fz], prediction_gamma)
    # The differential trap softening is a measured-size input times a
    # hydrodynamic coefficient; using it does not refit the target frequency.
    corr = row["anharmonic_corr"]
    raw_pred = pred[-1] / (1 + corr)
    # Independent positive frequency bounds. Since 2I+gamma*11' is positive,
    # its positive square root times diag(f_i²) times the same square root is
    # monotone in each f_i². Axis-corner boxes are conservative.
    low_f, high_f = fr - row["fr_width"], fr + row["fr_width"]
    low_e, high_e = eps - row["epsilon_width"], eps + row["epsilon_width"]
    min_axis = [split(low_f, high_e)[0], split(low_f, low_e)[1], fz]
    max_axis = [split(high_f, low_e)[0], split(high_f, high_e)[1], fz]
    # Ratio uncertainty observed in repeated runs; combine linearly rather
    # than counting the different errors as independent Gaussian variables.
    drift = common["repetition_fraction"]
    meas_hi = measure + row["fc_width"] + drift * measure
    meas_lo = measure - row["fc_width"] - drift * measure
    model_half = model["diagnostic_half_width_of_residual_fraction"]
    hydro_low = modes(min_axis, prediction_gamma)[-1] / (1 + corr) * (1 - model_half)
    hydro_high = modes(max_axis, prediction_gamma)[-1] / (1 + corr) * (1 + model_half)
    competitor_lower = 2 * min_axis[0]
    threshold = 1 - meas_hi / competitor_lower
    assert threshold > 0.025
    # Third observable at the same nominal trap: small axisymmetric trap
    # quadrupole and compressional motion are distinct eigenchannels.
    cylinder = modes([fr, fr, fz], prediction_gamma)
    assert abs(cylinder[1] / fr - math.sqrt(2)) < 1e-13
    return {"Harmonic_hydrodynamic_modes_Hz_axial_quadrupole_compression": list(pred),
            "hydro_raw_central_compression_Hz": raw_pred,
            "measured_minus_hydro_Hz": measure - raw_pred,
            "authors_displayed_corrected_ratio": (1 - row["ellipticity_corr"] + corr) * measure / fr,
            "measured_frequency_box_Hz": [meas_lo, meas_hi], "hydro_box_including_budget_Hz": [hydro_low, hydro_high],
            "boxes_overlap": bool(max(meas_lo, hydro_low) <= min(meas_hi, hydro_high)),
            "collisionless_uncoupled_axis_lines_Hz": [2 * fx, 2 * fy],
            "minimum_fractional_drop_to_allow_lower_collisionless_line": threshold,
            "gamma_1_harmonic_modes_Hz": list(modes([fx, fy, fz], 1)),
            "quadrupole_to_compression_ratio_for_this_trap": pred[1] / pred[-1]}


def duke(data):
    x, y, z = [data[key] / 2 for key in ["parametric_twice_fx_hz", "parametric_twice_fy_hz", "twice_fz_hz"]]
    actual = data["interacting_breathing_hz"]
    f = np.sort([x, y])
    hydro = modes([*f, z], 2 / 3)[-1]
    sigma = data["interacting_width"] + data["twice_fy_width"]
    hot_diff = data["hot_holdout_freq_hz"] - actual
    delta_corr = data["reported_hot_anharmonic_net_shift_hz"] - data["reported_anharmonic_net_shift_hz"]
    return {"hydro_elongated_geometric_Hz": math.sqrt(10 / 3) * math.sqrt(x * y),
            "hydro_full_axes_harmonic_Hz": hydro,
            "strong_measured_minus_hydro_full_Hz": actual - hydro,
            "strong_measured_minus_hydro_after_estimated_net_shift_Hz": actual - hydro - data["reported_anharmonic_net_shift_hz"],
            "gap_Hz_from_lower_collisionless_line_after_quoted_widths":
                data["parametric_twice_fy_hz"] - actual - sigma,
            "free_x_minus_calibrated_x_Hz": data["control_x_breathing_hz"] - 2 * x,
            "free_x_minus_alternative_y_Hz": data["control_x_breathing_hz"] - 2 * y,
            "free_x_from_y_gap_after_widths_Hz": data["control_x_breathing_hz"] - 2 * y
                                                - data["control_width"] - data["twice_fy_width"],
            "hot_minus_cold_raw_Hz": hot_diff, "hot_minus_cold_shift_estimate_Hz": delta_corr,
            "hot_minus_cold_residual_Hz": hot_diff - delta_corr,
            "hot_minus_cold_quoted_width_box_Hz": [hot_diff - delta_corr - data["interacting_width"] - data["hot_holdout_width"],
                                                  hot_diff - delta_corr + data["interacting_width"] + data["hot_holdout_width"]]}


def run(cfg):
    inn, model = cfg["innsbruck"], cfg["model"]
    rows = {r["name"]: row_result(r, inn, model) for r in inn["rows"]}
    damping = []
    for tau in model["test_relaxation_times_in_inverse_radial_frequency"]:
        # Q=<x²-y²>, D=<x vx-y vy>, P=<vx²-vy²> in oscillator units.
        matrix = np.array([[0., 2., 0.], [-1., 0., 1.], [0., -2., -1/tau]])
        pole = max(np.linalg.eigvals(matrix), key=lambda v: v.imag)
        d, f = -pole.real, pole.imag
        S = f*f + d*d
        assert abs(8*d*d - (4-S)*(S-2)) < 2e-13
        damping.append({"omega_trap_tau": tau, "frequency_over_fr": f, "damping_over_omega_r": d})
    return {"quadrupole_damping_maximum_over_omega_r": 1/math.sqrt(8), "single_relaxation_examples": damping,
            "unitary_long_cylinder_frequencies": {"radial_quadrupole_over_fr": math.sqrt(2),
                "radial_compression_over_fr": math.sqrt(10 / 3), "axial_compression_over_fz": math.sqrt(12 / 5),
                "radial_quadrupole_over_compression": math.sqrt(3 / 5)},
            "innsbruck": rows, "duke": duke(cfg["duke"])}


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for u, v in zip(a, b):
            compare(u, v)
    else:
        assert math.isclose(a, b, abs_tol=2e-10, rel_tol=2e-11), (a, b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = BASE / "results.json"
    results = run(json.loads((BASE / "inputs.json").read_bytes()))
    if args.write:
        output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        compare(results, json.loads(output.read_bytes()))
        print("2948 collective modes, independent trap calibration, and finite budgets verified")

