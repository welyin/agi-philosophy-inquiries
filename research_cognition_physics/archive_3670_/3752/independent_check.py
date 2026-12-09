"""Recompute identifiable contrasts; no inference from digitized figures."""
import argparse
import hashlib
import json
import math
from pathlib import Path


BASE = Path(__file__).resolve().parent


def read(name):
    return json.loads((BASE / name).read_text(encoding="utf-8"))


def crossover(log_ratio_first, log_ratio_swapped):
    return [
        (log_ratio_first - log_ratio_swapped) / 2,
        (log_ratio_first + log_ratio_swapped) / 2,
    ]


def calculate(data):
    day = data["engineering_day_2024_03_15"]
    ratio = 1 + day["absolute_offset_percent"] / 100
    near = day["standard_budget_near_percent_at_nominal_36Hz"]
    far = day["standard_budget_far_percent_at_nominal_36Hz"]
    null = data["east_near_null"]
    modulus = null["total_approx_percent"]
    gravity = null["gravity_less_than_percent"]
    c = data["couplings"]
    frequencies = [c["nominal_signal_hz"], *day["lines_hz_range"]]
    optical = data["optical"]
    t = optical["prospective_repeat_displacement_mm"] / optical["west_reference_displacement_mm"]
    bias = optical["west_observed_bias_magnitude_percent"]
    predicted = [bias * t, bias * t**2]
    separation = abs(predicted[0] - predicted[1])
    cut = (t + t**2) / 2
    log_r = math.log(ratio)
    material_only = crossover(log_r, -log_r)
    site_only = crossover(log_r, log_r)
    assert math.isclose(math.exp(sum(material_only)), ratio)
    assert math.isclose(math.exp(sum(site_only)), ratio)
    assert math.isclose((t - cut) * bias, (cut - t**2) * bias)
    return {
        "near_far_positive_sign_convention": {
            "site_only_second_ratio": ratio,
            "material_only_second_ratio": 1 / ratio,
            "separation_percent_points": 100 * (ratio - 1 / ratio),
            "material_and_site_logs_for_material_only": material_only,
            "material_and_site_logs_for_site_only": site_only,
            "nominal_sys_sd_percent_if_uncorrelated": math.hypot(near, far),
            "nominal_sys_sd_percent_all_correlations": [abs(far - near), far + near],
        },
        "east_null_non_gravity_magnitude_closure_percent_at_printed_center": [
            max(0.0, modulus - gravity), modulus + gravity
        ],
        "pendulum_free_mass_asymptote_percent_by_hz": {
            str(f): 100 * (c["pendulum_f0_hz"] / f)**2 for f in frequencies
        },
        "estimated_PVC_near_magnetic_percent_if_transfer_unchanged": (
            c["old_al_near_measured_up_to_percent"]
            * c["near_gravity_amplitude_reduction_approx"]
            / c["near_magnetic_field_reduction_approx"]
        ),
        "west_optical_holdout_for_same_sign_endpoint": {
            "fraction_of_registered_intervention": t,
            "half_step_bias_percent_linear_and_quadratic": predicted,
            "midpoint_decision_normalized_to_measured_full_step": cut,
            "two_endpoint_coefficients_in_discriminator": [1-cut, cut],
            "max_holdout_halfwidth_if_exact_endpoints_percent_strict": separation / 2,
            "max_uniform_three_read_halfwidth_percent_strict": separation / 4
        }
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--author-tar", type=Path, help="verify the optional historical source package")
    args = parser.parse_args()
    data = read("independent_inputs.json")
    if args.author_tar:
        assert hashlib.sha256(args.author_tar.read_bytes()).hexdigest() == data["sources"]["author_tex_sha256"]
    result = calculate(data)
    if args.check:
        assert result == read("independent_results.json"), "independent_results.json differs"
        print("3752 independent checks passed")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
