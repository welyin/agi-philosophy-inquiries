"""Transported strontium calibration and a held-out lunar clock modulation."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def compute(data):
    c = data["c_m_s"]
    g = data["standard_gravity_m_s2"]
    icon = data["icon"]
    tide = data["hou"]
    reference, sigma_reference = icon["geodetic_potential_m2_s2"]
    measured, sigma_measured = icon["published_combined_m2_s2"]
    gain = measured / reference
    gain_sigma = math.hypot(sigma_measured, gain * sigma_reference) / reference
    scale_peak = tide["m2_model_fractional_peak"]
    predicted_y = gain * scale_peak
    omega = 2 * math.pi * tide["m2_scan_frequency_uHz"] * 1e-6
    count_scale = tide["fractional_ratio_per_beat_Hz_2026"]
    estimate_cm, sigma_cm = tide["m2_scan_height_peak_cm"]
    height_cm = predicted_y * c*c / g * 100
    scan_y = estimate_cm / 100 * g / (c*c)
    scan_sigma = sigma_cm / 100 * g / (c*c)
    results = {
        "europe": {
            "geodesy_predicts_remote_minus_local_fractional": reference / c**2,
            "potential_observed_minus_geodesy_m2_s2": {
                name: icon[name][0] - reference
                for name in ("riken_clock_potential_m2_s2", "ptbt_clock_potential_m2_s2")
            },
            "gain": gain,
            "gain_sigma_independent_geodesy": gain_sigma,
            "gain_sigma_any_correlation_upper": (sigma_measured + gain * sigma_reference) / reference,
            "two_clock_route_difference_m2_s2": (
                icon["riken_clock_potential_m2_s2"][0] - icon["ptbt_clock_potential_m2_s2"][0]
            )
        },
        "china_held_out": {
            "predicted_m2_fractional_peak": predicted_y,
            "predicted_m2_height_peak_cm": height_cm,
            "predicted_m2_counter_peak_mHz_2026": 1000 * predicted_y / count_scale,
            "predicted_m2_signed_time_integral_amplitude_fs": 1e15 * predicted_y / omega,
            "predicted_equivalent_time_peak_to_peak_fs": 2e15 * predicted_y / omega,
            "two_way_differential_delay_amplitude_to_mimic_fs": 2e15 * predicted_y / omega,
            "m2_at_peak_plus_minus_quarter_period_s": math.pi / (2 * omega),
            "scan_counter_equivalent_2026_mHz": 1000 * scan_y / count_scale,
            "scan_counter_sigma_2026_mHz": 1000 * scan_sigma / count_scale,
            "scan_minus_prediction_cm": estimate_cm - height_cm,
            "template_fit_minus_prediction": {},
            "beat_between_scan_centers_days": 1e6 / (
                tide["s2_scan_frequency_uHz"] - tide["m2_scan_frequency_uHz"]
            ) / 86400
        }
    }
    for key in ("full_template_response", "lunar_group_response", "solar_group_response"):
        amplitude, sigma = tide[key]
        results["china_held_out"]["template_fit_minus_prediction"][key] = {
            "difference": amplitude - gain,
            "standard_uncertainty_excluding_model_error": math.hypot(sigma, gain_sigma)
        }
    assert abs(scan_y / scan_sigma - estimate_cm / sigma_cm) < 1e-12
    assert abs(omega * (predicted_y / omega) - predicted_y) < 1e-28
    return results


def close(actual, expected):
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(close(v, expected[k]) for k, v in actual.items())
    return math.isclose(actual, expected, rel_tol=2e-11, abs_tol=1e-29)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    results = compute(inputs)
    target = HERE / "results.json"
    if args.check:
        assert close(results, json.loads(target.read_text(encoding="utf-8")))
        print("3614 OK")
    else:
        target.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
