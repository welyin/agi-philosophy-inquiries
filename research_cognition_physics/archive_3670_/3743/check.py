"""Optical-to-mechanical transfer on the two published Fiaschi silicon devices."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def calculate(inputs):
    device = inputs["device"]
    la, lb = device["optical_wavelength_nm"]
    ma, mb = device["mechanical_GHz"]
    c = inputs["speed_of_light_m_per_s"]
    lo, hi = inputs["normal_Si_mass_interval_u"]
    dm = device["mechanical_print_half_step_GHz"]
    dl = device["optical_wavelength_print_half_step_nm"]
    optical_GHz = c / la
    optical_ratio = la / lb
    mass_ratio = math.sqrt(hi / lo)
    mass_log = math.log(mass_ratio)
    mechanical_log = math.log(mb / ma)
    mechanical_log_low = math.log((mb - dm) / (ma + dm))
    printed_max = (la + dl) / (lb - dl)
    screen = device["screen_optical_GHz"]
    screen_max = 1 + screen * (la + dl) / c
    nominal_screen_max = 1 + screen / optical_GHz
    optical_log = math.log(optical_ratio)
    residual_log_low = mechanical_log_low - mass_log - math.log(screen_max)
    q_threshold = (mechanical_log_low - mass_log) / math.log(screen_max)
    predicted = ma * optical_ratio
    bulk = inputs["independent_bulk_dispersion"]
    bulk_q = 1 - bulk["wavelength_um"] * bulk["dn_dlambda_per_um"] / bulk["n"]
    control = inputs["intervention_design"]
    detuning_GHz = control["optical_lock_detuning_bound_MHz_at_each_endpoint"] / 1000
    endpoint_ratio = (optical_GHz + detuning_GHz) / (optical_GHz - detuning_GHz)
    mechanical_control_threshold_kHz = ma * (endpoint_ratio - 1) * 1e6
    centers_margin = 2 * control["single_mechanical_center_error_bound_kHz"]
    return {
        "A_optical_GHz": optical_GHz,
        "optical_gap_MHz_from_wavelengths": optical_GHz * math.expm1(optical_log) * 1000,
        "mechanical_gap_MHz": (mb - ma) * 1000,
        "predicted_B_GHz_same_composition": predicted,
        "predicted_same_composition_gap_kHz": (predicted - ma) * 1e6,
        "predicted_B_GHz_at_nominal_wavelengths_normal_Si": [
            predicted / mass_ratio, predicted * mass_ratio
        ],
        "max_gap_MHz_fixed_nominal_A_1GHz_screen_normal_Si":
            ma * (nominal_screen_max * mass_ratio - 1) * 1000,
        "positive_observed_minus_predicted_min_MHz": {
            "optical_centers_rounding_and_both_mechanical_roundings":
                (mb - dm - (ma + dm) * printed_max * mass_ratio) * 1000,
            "allow_full_1GHz_screen_both_mechanical_roundings":
                (mb - dm - (ma + dm) * screen_max * mass_ratio) * 1000
        },
        "strict_full_screen_and_rounding_minimum": {
            "extra_log_response": residual_log_low,
            "stiffness_alone_factor": math.exp(2 * residual_log_low),
            "extra_effective_optical_path_or_sound_speed_factor": math.exp(residual_log_low),
            "minimum_average_scale_per_optical_log_response": q_threshold,
            "minimum_detuning_GHz_if_homothety": c / (la + dl) *
                math.expm1(mechanical_log_low - mass_log)
        },
        "nominal_no_frequency_rounding": {
            "scale_per_optical_log_if_same_mass": mechanical_log / optical_log,
            "scale_per_optical_log_at_best_natural_mass": (mechanical_log - mass_log) / optical_log,
            "min_scale_per_optical_log_under_1GHz_screen":
                (mechanical_log - mass_log) / math.log(nominal_screen_max),
            "min_optical_detuning_GHz_under_homothety": optical_GHz *
                math.expm1(mechanical_log - mass_log),
            "peak_gap_1GHz_no_mass_kHz": ma / optical_GHz * 1e6
        },
        "bulk_reference_30K_1p5um_all_field_in_Si_q": bulk_q,
        "two_control_locked_optics_design": {
            "allowed_mechanical_change_under_homothety_kHz": mechanical_control_threshold_kHz,
            "observed_difference_threshold_with_two_center_errors_kHz":
                mechanical_control_threshold_kHz + centers_margin
        }
    }


def close_nested(left, right):
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(close_nested(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(close_nested(a, b) for a, b in zip(left, right))
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(json.loads((HERE / "inputs.json").read_text(encoding="utf-8-sig")))
    bounds = result["strict_full_screen_and_rounding_minimum"]
    assert 280 < bounds["minimum_average_scale_per_optical_log_response"] < 300
    assert bounds["stiffness_alone_factor"] > 1.0029
    assert 7.7 < min(result["positive_observed_minus_predicted_min_MHz"].values()) < 7.9
    assert 0.32 < result["predicted_same_composition_gap_kHz"] < 0.35
    results_path = HERE / "results.json"
    if args.check:
        assert close_nested(result, json.loads(results_path.read_text(encoding="utf-8-sig")))
        print("3743 OK")
    else:
        results_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
