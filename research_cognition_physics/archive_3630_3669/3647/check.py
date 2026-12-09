"""Three observable consequences of a dispersive optical avoided crossing."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def solve(data):
    g_hz = data["linear_calibration_fig7a"]["linear_vacuum_MHz"] * 1e6
    gap = data["optical_fig4"][0]["signed_center_gap_GHz"] * 1e9
    fitted = data["static_holdout_fig7b"]["upper_quadratic_vacuum_Hz"]
    noise = data["mechanical_noise_fig6"]
    fm = noise["fundamental_MHz"] * 1e6
    zpf = data["indicative_zpf_fm_section_IVC"] * 1e-15
    h = data["planck_J_s"]
    center = g_hz**2 / gap
    ratio = fitted / center
    relative_gap = ratio ** (-1 / 3)
    slope_fraction = math.sqrt(1 - 1 / relative_gap**2)
    residual_slope = g_hz * slope_fraction
    bare_offset = gap * math.sqrt(relative_gap**2 - 1)
    rows = []
    for entry in data["optical_fig4"]:
        curvature = g_hz**2 / (entry["signed_center_gap_GHz"] * 1e9)
        rows.append({
            "V2_V": entry["V2_V"], "curvature_even_Hz": curvature,
            "freq_shift_Hz_per_even_photon": 2 * curvature,
            "freq_shift_Hz_per_odd_photon": -2 * curvature,
        })
    fine = data["optical_fig5"]
    fit_gap = fine["center_gap_GHz"]
    width = fine["fit_95_halfwidth_GHz"]
    alt_offset = data["illustrative_competitor_abs_bare_separation_over_center_gap"]
    alt_curvature = center / (1 + alt_offset**2)**1.5

    # Differentiate eigenvalues at fixed bare detuning using x in units of x_zpf.
    # Moderate step chosen for cancellation control in addition of GHz frequencies.
    half_offset = bare_offset / 2
    step = 20.0
    upper = lambda x: math.hypot(gap / 2, half_offset + g_hz * x)
    numerical_slope = (upper(step) - upper(-step)) / (2 * step)
    numerical_quadratic = (upper(step) + upper(-step) - 2 * upper(0)) / (2 * step**2)
    assert math.isclose(numerical_slope, residual_slope, rel_tol=2e-6)
    assert math.isclose(numerical_quadratic, fitted, rel_tol=2e-6)
    assert math.isclose((1 - slope_fraction**2)**1.5, ratio)
    assert math.isclose(rows[-1]["curvature_even_Hz"], -2 * rows[0]["curvature_even_Hz"])

    return {
        "50GHz_prediction_vs_holdout": {
            "center_quadratic_Hz": center, "upper_static_fit_Hz": fitted,
            "measured_fit_over_center_prediction": ratio,
            "deficit_Hz": center - fitted, "deficit_percent": 100 * (1 - ratio),
            "upper_center_spring_N_per_m_per_photon": 2 * h * center / zpf**2,
            "upper_fitted_spring_N_per_m_per_photon": 2 * h * fitted / zpf**2,
            "center_Hz_per_photon": 2 * center, "fitted_Hz_per_photon": 2 * fitted,
            "undamped_two_mode_relative_dynamic_correction": (fm / gap)**2 / (1 - (fm / gap)**2),
        },
        "noise_holdout": {
            "second_harmonic_prediction_MHz": 2 * noise["fundamental_MHz"],
            "reported_approximate_peak_MHz": noise["double_frequency_approx_MHz"],
        },
        "if_all_deficit_is_detuning": {
            "required_local_gap_GHz": gap * relative_gap / 1e9,
            "required_abs_bare_slot_separation_GHz": bare_offset / 1e9,
            "abs_differential_slope_fraction": slope_fraction,
            "abs_local_linear_vacuum_MHz": residual_slope / 1e6,
            "residual_abs_force_per_upper_photon_pN": h * residual_slope / zpf * 1e12,
        },
        "at_zero_bare_detuning_alternatives": {
            "linear_vacuum_MHz_if_no_extra_curvature": math.sqrt(gap * fitted) / 1e6,
            "extra_common_mode_quadratic_Hz": fitted - center,
            "lower_branch_quadratic_Hz_if_common_term": fitted - 2 * center,
            "lower_branch_quadratic_Hz_if_pure_detuning": -fitted,
        },
        "near_center_competitor_preserving_upper_static_fit": {
            "local_gap_GHz": gap * math.hypot(1, alt_offset) / 1e9,
            "abs_local_slope_MHz": g_hz * alt_offset / math.hypot(1, alt_offset) / 1e6,
            "added_common_quadratic_Hz": fitted - alt_curvature,
            "lower_quadratic_Hz": fitted - 2 * alt_curvature,
        },
        "parity_selected_center_predictions_given_constant_g": rows,
        "small_gap_squared_coupling_Hz_conditional_on_exact_g": {
            "at_12p2_GHz": g_hz**2 / (fit_gap * 1e9),
            "mapped_gap_95_interval_only": [g_hz**2 / ((fit_gap + width) * 1e9),
                                             g_hz**2 / ((fit_gap - width) * 1e9)],
        },
    }


def check_tree(calc, archived):
    if isinstance(calc, dict):
        assert calc.keys() == archived.keys()
        for key, value in calc.items():
            check_tree(value, archived[key])
    elif isinstance(calc, list):
        assert len(calc) == len(archived)
        for value, saved in zip(calc, archived):
            check_tree(value, saved)
    else:
        assert math.isclose(calc, archived, rel_tol=2e-12, abs_tol=1e-15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = solve(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    saved = HERE / "results.json"
    if args.check:
        check_tree(result, json.loads(saved.read_text(encoding="utf-8")))
        print("3647 OK")
    else:
        saved.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
