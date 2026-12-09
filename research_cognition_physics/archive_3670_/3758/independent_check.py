"""Test a tagged transfer and the unconditional Bell witness, including erasures."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def highest_cosine_integral(probability, sigma, points=48):
    """Integral on the top probability mass of cos(B), B normal, folded to [-pi, pi]."""
    period = 2 * math.pi
    images = range(-3, 4)
    assert math.erfc(3.5 * period / (math.sqrt(2) * sigma)) < 1e-100

    def folded_probability(angle):
        scale = math.sqrt(2) * sigma
        return sum((math.erf((period * j + angle) / scale)
                    - math.erf((period * j - angle) / scale)) / 2 for j in images)

    low, high = 0.0, math.pi
    for _ in range(64):
        mid = (low + high) / 2
        if folded_probability(mid) < probability:
            low = mid
        else:
            high = mid
    angle = (low + high) / 2
    nodes, weights = np.polynomial.legendre.leggauss(points)
    b = angle * nodes
    density = sum(np.exp(-0.5 * ((b + period*j) / sigma)**2) for j in images)
    integral = angle * np.dot(weights, np.cos(b) * density) / (sigma * math.sqrt(2*math.pi))
    return float(integral), angle


def bell_from_correlations(p, signed_visibility_sum):
    return (1 + p + 2*signed_visibility_sum) / 4


def explicit_density_check(p, coherence):
    # Successful Bell support in |00>, |11>; faileds give I/4 in this example.
    rho = np.eye(4) * ((1 - p) / 4)
    rho[0, 0] += p/2
    rho[3, 3] += p/2
    rho[0, 3] = rho[3, 0] = coherence/2
    assert np.linalg.eigvalsh(rho).min() >= -1e-12
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])
    c = [np.trace(rho @ np.kron(op, op)).real for op in [x, y, z]]
    assert np.allclose(c, [coherence, -coherence, p])
    projector = (np.eye(4) + np.kron(x, x) - np.kron(y, y) + np.kron(z, z))/4
    assert np.isclose(np.trace(projector @ rho).real, bell_from_correlations(p, coherence))


def compute():
    inputs = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))
    prior = json.loads((HERE / inputs["prior"]).read_text(encoding="utf-8-sig"))
    hot = next(row for row in prior["thermal_rows"] if row["T_K"] == inputs["hot_temperature_K"])
    p = inputs["p_arrival_floor"]
    e = inputs["error_tag_upper_per_emitted"]
    v = hot["V"]
    v_low = hot["V_interval_from_cold_calibration"][0]
    phase_sigma = math.sqrt(hot["face_variance"])
    xi = hot["phase_rows"]["gapped_register"]["work_overlap"]
    abs_moment_floor = v_low - (1-p) - 2*e
    disjoint_rewards = []
    cut_angles = []
    for mass in [e, 1-p+e]:
        integral, cut = highest_cosine_integral(mass, phase_sigma)
        test_integral, _ = highest_cosine_integral(mass, phase_sigma, points=24)
        assert np.isclose(integral, test_integral, rtol=1e-12)
        disjoint_rewards.append(integral)
        cut_angles.append(cut)
    sharp_gaussian = v - sum(disjoint_rewards)
    assert v-(1-p)-2*e <= sharp_gaussian <= p*(1-2*e)*v
    assert (1+v_low)/2 >= 1-p+e  # two-point cos(B) witness attains the moment-only bound
    eps = math.sqrt(2 * math.log(6 / inputs["three_axis_failure_probability"])
                    / inputs["independent_trials_per_axis"])
    f_margin = 3*(eps + inputs["correlation_systematic_per_axis"])/4
    z_values = {
        "blind_uncompensated_independent_flags_nominal": p*xi*v,
        "perfect_label_independent_flags_nominal": p*v,
        "eight_percent_error_independent_flags_nominal": p*(1-2*e)*v,
        "arbitrary_common_selection_low_face_calibration_moment_bound": abs_moment_floor,
        "arbitrary_common_selection_nominal_wrapped_gaussian_sharp_bound": sharp_gaussian,
        "dephased_after_physical_delivery": 0.0,
    }
    examples = {}
    for name, zval in z_values.items():
        explicit_density_check(p, zval)
        examples[name] = {"signed_X_and_minus_Y": round(zval, 9),
                          "all_attempt_bell_overlap": round(bell_from_correlations(p, zval), 9)}
    # Same actual pulse as the main calculation, where arrivals are rare and rail-dependent.
    short = json.loads((HERE / inputs["short_gate_main_results"]).read_text(encoding="utf-8-sig"))
    settings = json.loads((HERE / inputs["short_gate_main_settings"]).read_text(encoding="utf-8-sig"))
    pulse = next(row for row in short["pulse_rows"] if row["T_K"] == hot["T_K"])
    p_short_min, p_short_max = pulse["all_trigger_arrival_interval"]
    direct = pulse["leading_arrival_by_input_rail"][0]
    error_including_dyson = pulse["calibration_quadrature_and_Dyson_probability_halfwidth_by_rail"][0]
    dyson = short["Dyson_absolute_probability_or_coherence_remainder"]
    angle_tolerance = settings["clock_and_phase_analysis_max_abs_error_rad"]
    support_error = settings["total_nonstatistical_transport_witness_halfwidth_additional"]
    # A perfect energy label cancels the gapped-Z branch phase on every successful traversal.
    corrected = (direct - error_including_dyson + dyson)*v_low*math.cos(angle_tolerance) - dyson
    tag_error = inputs["short_gate_error_fraction_among_arrivals_example"] * p_short_max
    short_table = {
        "actual_arrival_interval": [p_short_min, p_short_max],
        "best_completed_Bell_overlap_even_for_perfect_delivery_at_upper_arrival":
            (1+3*p_short_max)/4,
        "perfect_tag_nominal_witness_all_emitted": direct*v,
        "perfect_tag_conservative_witness_including_other_systematics": corrected-support_error,
        "largest_extra_wrong_delivered_tag_per_emitted_before_loss_of_positive_margin":
            (corrected-support_error)/2,
        "example_eight_percent_error_among_arrivals_wrong_per_emitted_upper": tag_error,
        "corrected_witness_floor_including_eight_percent_of_arrivals_and_other_systematics":
            corrected-support_error-2*tag_error,
        "if_only_eight_percent_of_all_attempts_known_worst_flip_cost": 2*min(e, p_short_max),
    }
    target = (corrected - support_error - 2*tag_error)/2
    variance_cap = 4*p_short_max
    short_table["trials_one_sided_99_percent_if_actual_independent_arrival_bound_certified"] = math.ceil(
        (2*variance_cap + 2*target) * math.log(1/inputs["three_axis_failure_probability"]) / target**2)
    assert 0 < corrected-support_error-2*tag_error < p_short_max
    return {
        "actual_hardware_data": False,
        "hot_ground_tag_probability": round((1+xi)/2, 9),
        "top_cosine_thresholds_in_rad_for_error_and_error_plus_loss":
            [round(a, 9) for a in cut_angles],
        "examples": examples,
        "short_gate_with_locally_flagged_vacuum":
            {key: round(value, 10) if isinstance(value, float) else value
             for key, value in short_table.items()},
        "each_correlation_stat_halfwidth": round(eps, 9),
        "all_attempt_Bell_stat_and_systematic_halfwidth": round(f_margin, 9),
        "measured_Bell_threshold_at_99_percent_known_calibrations": round(0.5+f_margin, 9),
        "example_extra_Bell_margin_if_one_percent_adversarial_sign_errors_each_axis":
            round(1.5 * inputs["unaccounted_signed_records_example_per_axis"], 9),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = compute()
    path = HERE / "independent_results.json"
    if args.check:
        if output != json.loads(path.read_text(encoding="utf-8-sig")):
            raise SystemExit("3758 independent results differ")
        print("3758 independent check passed")
    else:
        print(json.dumps(output, indent=2, allow_nan=False))
