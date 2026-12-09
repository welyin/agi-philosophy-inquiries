"""Compare a switching measurement, an interference measurement and a phonon readout."""
import argparse
import json
import math
from pathlib import Path

RESULT = Path(__file__).with_name("independent_results.json")


def ring_frequency(radius_um):
    hbar = 6.62607015e-34 / math.tau
    sodium_mass = 22.989769282 * 1.66053906660e-27
    return hbar / (math.tau * sodium_mass * (1e-6 * radius_um) ** 2)


def ring_flow(fractions, densities, winding, drive):
    def average(values):
        return sum(weight * value for weight, value in zip(fractions, values))
    assert math.isclose(sum(fractions), 1.0)
    mean_d = average(densities)
    inverse_d = average([1.0 / d for d in densities])
    factor = 1.0 / (mean_d * inverse_d)
    current_rot = (winding - drive) / inverse_d
    lab = [drive + current_rot / d for d in densities]
    angular_momentum = average([v * d for v, d in zip(lab, densities)]) / mean_d
    assert math.isclose(average(lab), winding, abs_tol=1e-14)
    assert math.isclose(angular_momentum, drive + (winding - drive) * factor, abs_tol=1e-14)
    return {"F": factor, "velocity_over_hbar_per_mR": lab,
            "angular_momentum_per_atom_hbar": angular_momentum}


def evaluate():
    r_um, r_err = 19.5, 0.4
    freq = ring_frequency(r_um)
    observed, observed_err = 1.05, 0.05
    geom_error = 2 * freq * r_err / r_um
    rate, rate_err = 1.25, 0.07  # degree/ms, independently calibrated from the sound ring
    t_ms, lifetime_ms = 35.1, 25.6
    f0 = rate * 1000 / 360
    return {
        "round": 3146,
        "switching_ring_2014": {
            "measured_radius_um": [r_um, r_err],
            "calculated_spacing_Hz": freq,
            "geometry_only_propagated_sigma_Hz": geom_error,
            "one_sigma_geometry_argument_range_Hz": [ring_frequency(r_um + r_err), ring_frequency(r_um - r_err)],
            "reported_expected_spacing_Hz": [1.19, 0.04],
            "spacing_from_observed_centers_assuming_symmetry_Hz": [observed, observed_err],
            "geometry_minus_center_Hz": freq - observed,
            "effective_radius_from_center_um": r_um * math.sqrt(freq / observed)},
        "stationary_piecewise_profile_prediction_only": {
            "fractions": [0.8, 0.2], "densities": [1, 0.25], "drive_over_f0": 0.6,
            "winding_0": ring_flow([0.8, 0.2], [1, 0.25], 0, 0.6),
            "winding_1_same_density": ring_flow([0.8, 0.2], [1, 0.25], 1, 0.6)},
        "different_sound_ring_2016": {
            "geometry_input_deg_per_ms": [rate, rate_err],
            "zero_flow_measured_phonon_Hz": [79.3, 0.3],
            "measured_amplitude_decay_ms": [lifetime_ms, 0.1],
            "holding_time_ms": t_ms, "independent_shots": 614,
            "unit_winding_predicted_angle_deg": t_ms * rate,
            "angle_sigma_geometry_only_deg": t_ms * rate_err,
            "predicted_remaining_amplitude_ratio": math.exp(-t_ms / lifetime_ms),
            "unit_winding_predicted_q1_opposite_branch_pair_Hz": [79.3 - f0, 79.3 + f0],
            "predicted_q2_branch_separation_Hz": 4 * f0,
            "predicted_q2_separation_sigma_Hz": 4 * rate_err * 1000 / 360,
            "fit_based_sign_confidences_minus_and_plus": [0.90, 0.95]},
        "sources": ["https://arxiv.org/pdf/1402.2958", "https://arxiv.org/abs/1406.1095",
                    "https://arxiv.org/pdf/1509.04759"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = evaluate()
    if args.check:
        assert json.loads(RESULT.read_text(encoding="utf-8")) == data
        print("3146 independent check OK")
    else:
        RESULT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

