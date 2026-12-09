"""Single-atom two-time gate: exact instrument and published-data bounds."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def check_circuit():
    # Indices are (atom up/down, photon 1 R/L, photon 2 R/L).
    rotation = np.array([[1, -1], [1, 1]]) / math.sqrt(2)
    r = np.kron(rotation, np.eye(4))
    interaction_1 = np.diag([-1, -1, 1, 1, 1, 1, 1, 1])
    interaction_2 = np.diag([-1, 1, -1, 1, 1, 1, 1, 1])
    circuit = r @ interaction_2 @ r.T @ interaction_1 @ r
    z1 = np.diag([-1, -1, 1, 1])
    gate = np.diag([1, 1, -1, 1])
    up, down = circuit[:4, :4], circuit[4:, :4]
    for corrected in (z1 @ up, down):
        np.testing.assert_allclose(corrected, gate / math.sqrt(2), atol=2e-15)
        np.testing.assert_allclose(corrected.T @ corrected, np.eye(4) / 2, atol=2e-15)
    d = np.array([1, 1j]) / math.sqrt(2)
    a = np.array([-1j, -1]) / math.sqrt(2)
    right, left = np.eye(2)
    target = (np.kron(d, left) + np.kron(a, right)) / math.sqrt(2)
    output = gate @ np.kron(d, d)
    assert np.isclose(abs(np.vdot(target, output)) ** 2, 1)
    assert abs(np.vdot(target, z1 @ target)) < 1e-15
    return {"branch_effect": "I4/2", "corrected_branch": "diag(+1,+1,-1,+1)/sqrt(2)",
            "complement_target_overlap": 0, "ideal_corrected_target_overlap": 1}


def compute(data):
    gate = data["gate"]
    f, sigma = gate["target_fidelity"]
    down, e_down = gate["corrected_down"]
    up, e_up = gate["corrected_up"]
    p = gate["observed_down_weight"]
    widths = data["sensitivity_in_reported_widths"]
    f_low = f - widths * sigma
    bounds = {}
    for key, value in (("central", f), ("lower_sensitivity_endpoint", f_low)):
        bounds[key] = {
            "target_fidelity": value, "negativity_min": value - 0.5,
            "nonseparable_component_weight_min": 2 * value - 1,
            "complement_feedback_fidelity_max": 1 - value,
            "random_feedback_interval": [value / 2, 0.5],
            "true_single_pair_fraction_needed_to_cross_half": 2 * (1 - value)}
    bounds["feedback_off_central_interval"] = [p * down, p * down + (1-p) * (1-up)]
    bounds["feedback_off_sensitivity_box"] = [
        p * (down-widths*e_down), p*(down+widths*e_down)+(1-p)*(1-up+widths*e_up)]

    mu = gate["mean_incident_photons_per_pulse"]
    eta = math.prod(gate["one_photon_factors"])
    single_pair = (mu * math.exp(-mu)) ** 2
    both_populated = math.expm1(-mu) ** 2
    coincidence = math.expm1(-mu * eta) ** 2
    good = single_pair * eta ** 2
    fraction = good / coincidence
    floor = math.exp(-2*mu)
    separate = data["separate_transfer_experiment"]
    write = separate["write_fidelity"]
    read = separate["read_selected_branch_fidelity"]
    # Actual unitary phase errors that have those same two sphere-average overlaps.
    phase_w, phase_r = [math.acos(math.sqrt((3*x[0]-1)/2)) for x in (write, read)]
    paired_identity = [(1 + 2 * math.cos(phase_w + sign * phase_r) ** 2) / 3
                       for sign in (1, -1)]
    return {
        "ideal": check_circuit(),
        "conditional_witness_and_new_feedback_tests": bounds,
        "reported_width_gap_above_separable": (f - 0.5) / sigma,
        "launch_and_transmission": {
            "one_photon_optical_transmission": eta,
            "two_single_photons_optical_transmission": eta**2,
            "one_photon_in_each_incident_pulse": single_pair,
            "both_incident_nonempty": both_populated,
            "at_least_one_extra_among_both_nonempty": 1-single_pair/both_populated,
            "optical_coincidence_under_threshold_model": coincidence,
            "one_incident_per_pulse_and_both_survive": good,
            "true_single_pair_share_of_threshold_coincidences": fraction,
            "true_single_pair_share_floor_for_unknown_linear_efficiency": floor,
            "f11_min_at_low_endpoint_nominal_optics": 1-(1-f_low)/fraction,
            "f11_min_at_low_endpoint_any_linear_efficiency": 1-(1-f_low)/floor,
            "extra_false_fraction_ceiling_at_low_endpoint": 1-2*(1-f_low)/floor,
            "possible_both_nonempty_extra_photon_launch_fraction": both_populated-single_pair},
        "separate_2015_memory": {
            "write_excess_over_authors_classical_ceiling": write[0]-separate["authors_write_classical_benchmark"],
            "same_individual_six_state_averages_two_possible_round_trip_averages": paired_identity}}


def rounded(value):
    if isinstance(value, float):
        return round(value, 11)
    if isinstance(value, list):
        return [rounded(v) for v in value]
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(compute(json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))))
    output = HERE / "results.json"
    if args.write:
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        if json.loads(output.read_text(encoding="utf-8")) != result:
            raise SystemExit("2999 stored results differ")
        print("2999: instrument, detected-state witness, feedback and photon-number bounds verified")


if __name__ == "__main__":
    main()
