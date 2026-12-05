"""Check identifiable rates and energies in two published sapphire data sets."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def rounded(number):
    return round(number, 10)


def compute():
    # H. Abele et al., arXiv:2512.06507v1, Fig. 5 and Sect. IV.
    low, high = 11.6, 28.7  # fitted rates/day
    nominal_high = 54.4  # transport simulation/day
    intrinsic_ratio = 0.17  # high-statistics conditional simulation
    measured_ratio = low / high
    differential_efficiency = measured_ratio / intrinsic_ratio
    minimum_flux_factor = low / (nominal_high * intrinsic_ratio)
    max_high_efficiency = 1 / differential_efficiency
    reconstructed = (minimum_flux_factor * nominal_high * intrinsic_ratio,
                     minimum_flux_factor * nominal_high * max_high_efficiency)
    assert abs(reconstructed[0] - low) < 1e-12 and abs(reconstructed[1] - high) < 1e-12
    box_ratio = (0.40 - 0.03 - 0.07) / (0.17 + 0.01 + 0.01)

    # G. Angloher et al., arXiv:2506.09059v1, table 2 / Secs. V–VI.
    kinetic, measured, statistical_scale = 1144.0, 1113.6, 6.5  # eV
    gain_without_hidden_energy = measured / kinetic
    gain_with_32_eV_stored = measured / (kinetic - 32.0)
    assert abs(gain_without_hidden_energy * kinetic -
               gain_with_32_eV_stored * (kinetic - 32.0)) < 1e-12
    gain_halfwidth = 0.005
    # Deterministic one-sided calibration bound plus stated Gaussian approximation.
    upper_reading = measured + 1.645 * statistical_scale
    missing_lower = max(0.0, kinetic - upper_reading / (1 - gain_halfwidth))
    strict_gain_for_positive_lower = 1 - upper_reading / kinetic
    # A single exponential level has two competing exits. Time unit is its half-life.
    branches = (0.25, 0.75)
    survival_for_chosen_partial_clock = [2 ** (-branch) for branch in branches]
    survival_for_earliest_clock = (
        survival_for_chosen_partial_clock[0] * survival_for_chosen_partial_clock[1])
    assert abs(survival_for_earliest_clock - 0.5) < 1e-12
    return {
        "round": 2352, "observations": "published fit summaries; no event-level reanalysis",
        "Munich_Al2O3": {"low_high_rates_per_day": [low, high],
            "rate_ratio_from_rounded_rates": rounded(measured_ratio),
            "nominal_high_simulated_rate_per_day": nominal_high,
            "model_intrinsic_ratio": intrinsic_ratio,
            "conditional_efficiency_low_over_high_required": rounded(differential_efficiency),
            "conditional_high_efficiency_upper": rounded(max_high_efficiency),
            "common_scale_lower_if_both_efficiencies_at_most_one": rounded(minimum_flux_factor),
            "fractional_plateau_halfwidth_required_central": rounded(
                (differential_efficiency - 1) / (differential_efficiency + 1)),
            "component_box_lower_efficiency_ratio": rounded(box_ratio),
            "component_box_lower_plateau_halfwidth": rounded((box_ratio - 1) / (box_ratio + 1))},
        "Gran_Sasso_Al2O3": {"kinematic_line_eV": kinetic, "fitted_line_eV": measured,
            "fitted_line_statistical_scale_eV": statistical_scale,
            "same_center_gain_zero_stored": rounded(gain_without_hidden_energy),
            "same_center_gain_32eV_stored": rounded(gain_with_32_eV_stored),
            "prompt_deficit_if_unit_gain_eV": rounded(kinetic - measured),
            "assumed_hard_gain_halfwidth": gain_halfwidth,
            "one_sided_Gaussian_95pct_lower_unobserved_prompt_eV": rounded(missing_lower),
            "strict_gain_halfwidth_threshold_for_positive_lower": rounded(
                strict_gain_for_positive_lower)},
        "independent_exponential_clocks_design_example": {
            "branch_weights": list(branches), "stopping_time_in_level_half_lives": 1,
            "conditional_survival_competing_exits_in_either_branch": 0.5,
            "conditional_survival_if_branch_preselected_and_single_partial_clock_used":
                [rounded(s) for s in survival_for_chosen_partial_clock],
            "unconditional_survival_wrong_sampler": rounded(sum(
                b * s for b, s in zip(branches, survival_for_chosen_partial_clock))),
            "unconditional_survival_earliest_partial_clock": rounded(survival_for_earliest_clock)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    payload = (json.dumps(compute(), indent=2, allow_nan=False) + "\n").encode("utf-8")
    path = Path(__file__).with_name("independent_results.json")
    if check:
        if path.read_bytes() != payload:
            raise SystemExit("2352 independent result mismatch")
    else:
        with path.open("xb") as stream:
            stream.write(payload)
    print("2352 independent", sha256(payload).hexdigest()[:12])
