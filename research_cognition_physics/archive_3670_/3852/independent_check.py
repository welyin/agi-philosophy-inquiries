"""Phase-conditioned one-body Raman-port audit for Kroeze et al. (2019)."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
I = json.loads((ROOT / "independent_inputs.json").read_text(encoding="utf-8"))


def port(density, angle, phase):
    # Effective row for final |up,q+> in the analyzer phase convention.
    row = np.array([np.exp(1j * phase) * np.sin(angle/2),
                    np.cos(angle/2), 0.0])
    return float(np.real(row @ density @ row.conj()))


def compute():
    photon = I["published_Fig4"]
    same, flip = photon["relative_sign_same"], photon["relative_sign_flipped"]
    n = same + flip
    stats = {"adjacent_phase_differences": n, "same_fraction": same/n,
             "bern_standard_error_if_independent": math.sqrt(same * flip / n**3),
             "mean_signed_adjacent_phase_product": (same-flip)/n}
    real_amplitudes = np.array(I["candidate_normalized_helix_amplitudes_relative_to_down"])
    amp = real_amplitudes / np.linalg.norm(real_amplitudes)
    settings = I["new_analyzer_assumptions_only"]
    q = I["published_Fig3"]
    momenta = np.array([[0, 0], q["q_plus_units_kr"], q["q_minus_units_kr"]])
    branches = []
    matrices = []
    for s in (1, -1):
        v = amp * np.array([1, s, s])
        rho = np.outer(v, v)
        dephased = rho.copy()
        dephased[0, 1:] = dephased[1:, 0] = 0.0
        assert np.array_equal(np.diag(rho), np.diag(dephased))
        omega = np.pi/2
        analysis_phase = 0 if s == 1 else np.pi
        out = [port(rho, omega, analysis_phase + shift) for shift in (0, np.pi)]
        mixture = [port(dephased, omega, analysis_phase + shift) for shift in (0, np.pi)]
        magnitude = float(2*abs(rho[0, 1]))
        assert np.isclose(out[0]-out[1], magnitude)
        assert np.isclose(mixture[0], mixture[1])
        branches.append({"branch": s, "spin_motion_populations": np.diag(rho).tolist(),
                         "mean_p_over_hbar_kr": (np.diag(rho) @ momenta).tolist(),
                         "kinetic_energy_over_Er": float(np.diag(rho) @ np.sum(momenta**2, axis=1)),
                         "phase_aligned_output_probabilities": out,
                         "spin_dephased_output_probabilities": mixture})
        matrices.append(rho)
    untagged = np.mean(matrices, axis=0)
    assert np.allclose(untagged, dephased)
    angle = settings["pulse_angle_deviation_rad"]
    delta = math.radians(settings["legal_shot_phase_deviation_degrees"])
    wrong = settings["worst_wrong_phase_branch_fraction"]
    error = settings["operator_error_per_setting_probability"]
    # Bad-tag shots may have a unit gain of the opposite sign. The good-shot
    # gain has the lower bound cos(angle)*cos(delta).
    signal = magnitude * ((1-wrong)*math.cos(angle)*math.cos(delta) - wrong)
    sep_limit = 2 * settings["true_wrong_port_max_per_port"] + 2 * error
    accuracy = settings["target_probability_difference_accuracy"]
    trials = math.ceil(math.log(2/settings["desired_two_sided_error"]) / accuracy**2)
    return {"published_optical_choice": stats, "normalized_candidate_branches": branches,
            "positive_lower_bound_on_coherent_difference_with_systematics": signal - 2*error,
            "spin_dephased_max_absolute_readout_difference": 2*error,
            "spin_motion_separable_max_difference_if_cross_ports_pass": sep_limit,
            "independent_trials_per_analyzer_phase_for_statistical_precision": trials,
            "hoeffding_two_sided_failure_bound": 2*math.exp(-trials*accuracy**2)}


def check_values(actual, expected):
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for k in actual:
            check_values(actual[k], expected[k])
    elif isinstance(actual, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            check_values(a, b)
    else:
        assert math.isclose(actual, expected, rel_tol=2e-12, abs_tol=1e-14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = ROOT / "independent_results.json"
    result = compute()
    if args.check:
        check_values(result, json.loads(output.read_text(encoding="utf-8")))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("3852 one-pulse spin-momentum readout audit passed")
