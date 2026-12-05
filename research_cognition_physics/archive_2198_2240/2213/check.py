"""Reconstruct equatorial correlations and test a physical, later partner."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Z = np.diag([1, -1])
PHI = np.array([1, 0, 0, 1]) / np.sqrt(2)
BELL = np.outer(PHI, PHI)


def frame(theta):
    return np.diag([1, np.exp(1j * theta)])


def axis(phi):
    return frame(phi) @ X @ frame(phi).conj().T


def paired_state(coef, even_population):
    u, v = coef[:2], coef[2:]
    state = np.diag([even_population, 1-even_population,
                     1-even_population, even_population]).astype(complex) / 2
    state[0, 3] = complex(*u) / 2
    state[1, 2] = complex(*v) / 2
    state += np.tril(state.conj().T, -1)
    return state


def observation(state, a, b):
    return np.trace(state @ np.kron(axis(a), axis(b))).real


def tomography(cfg):
    a, b, observed, width = np.asarray(cfg["september_rows"]).T
    design = np.array([np.cos(a+b), -np.sin(a+b), np.cos(a-b), -np.sin(a-b)]).T
    inv = np.linalg.inv(design)
    param = inv @ observed
    even, odd = np.linalg.norm(param[:2]), np.linalg.norm(param[2:])
    directions = np.r_[param[:2]/even, param[2:]/odd]
    weights = inv.T @ directions
    lower_widths = (even+odd-1)/(abs(weights) @ width)
    shifts = -np.sign(weights)*cfg["feasibility_example_step_in_reported_widths"]
    trial_e = observed + shifts*width
    trial = inv @ trial_e
    low, high = np.linalg.norm(trial[:2]), 1-np.linalg.norm(trial[2:])
    assert 0 < lower_widths < max(abs(shifts)) <= 1 and low <= high
    # Check both extremal Bell overlaps, preserving all four measured cells.
    for population in (low, high):
        state = paired_state(trial, population)
        assert np.linalg.eigvalsh(state).min() > -1e-12
        assert np.allclose([observation(state, x, y) for x, y in zip(a,b)], trial_e)
    measured_direction = inv[:2].T @ directions[:2]
    lower_amp_in_box = even - abs(measured_direction) @ width
    signs = np.array([1, -1, 1, 1])
    return {
        "chsh_table": abs(signs @ observed), "reported_error_quadrature": np.linalg.norm(width),
        "central_four_coefficients": param.tolist(), "central_moduli": [even, odd],
        "central_sum": even+odd, "minimum_max_shift_in_errors_at_least": lower_widths,
        "feasible_shift_in_errors": shifts.tolist(), "feasible_correlations": trial_e.tolist(),
        "feasible_four_coefficients": trial.tolist(), "feasible_population_interval": [low, high],
        "feasible_phase_matched_bell_overlap_interval": [low, (high+low)/2],
        "phase_matched_bell_overlap_lower_if_truth_in_one_width_box": lower_amp_in_box,
        "pure_input_fidelity_lower_within_box_given_aligned_full_transfer_operations": (1+2*lower_amp_in_box)/3,
    }, paired_state(trial, low), a, b


def teleport_choi(resource):
    """Explicit Bell instrument on input and A, Pauli correction on B; leave R intact."""
    initial = np.kron(BELL, resource)  # R, late input, A, B
    final = np.zeros((4, 4), complex)
    for correction in (I, X, Z, X @ Z):
        bell_vector = np.kron(I, correction) @ PHI
        readout = np.kron(np.kron(I, bell_vector.conj().reshape(1,4)), I)
        corrected = np.kron(I, correction.T) @ readout
        final += corrected @ initial @ corrected.conj().T
    return final


def later_partner(cfg, matched, a, b):
    # Give the example fair access to a known pair phase and an isotropic twirl.
    u = 2*matched[0, 3]
    even_pop = (matched[0, 0]+matched[3, 3]).real
    fidelity = (even_pop+abs(u))/2
    eta = (4*fidelity-1)/3
    resource = eta*BELL + (1-eta)*np.eye(4)/4
    channel = teleport_choi(resource)
    assert np.allclose(channel, resource)
    remaining = np.zeros_like(channel)
    for d, p in zip(cfg["opposite_frame_offsets_rad"], cfg["offset_probabilities"]):
        ua, ub = frame(d), frame(-d)
        pair_frame = np.kron(ua, ub)
        rotated_source = pair_frame @ matched @ pair_frame.conj().T
        for angle_a, angle_b in zip(a,b):
            assert np.isclose(observation(rotated_source, angle_a+d, angle_b-d),
                              observation(matched, angle_a, angle_b))
        # For an incoming fixed-basis state, first take components in A's frame.
        # (1 x U) acting on the input Bell state equals (U^T x 1) on its partner.
        external = np.kron(ua.conj(), ub)
        remaining += p * (external @ channel @ external.conj().T)
    assert np.isclose(np.trace(BELL @ remaining).real, (1+eta)/4)
    assert np.allclose(remaining, np.diag(np.diag(remaining)))
    return {"example_phase_matched_pair_fidelity": fidelity, "example_isotropic_eta": eta,
            "aligned_external_partner_entanglement_fidelity": np.trace(BELL @ channel).real,
            "opposite_unlogged_drift_external_partner_entanglement_fidelity":
                np.trace(BELL @ remaining).real,
            "minimum_real_differential_contrast_to_exceed_half_for_this_example":
                (1-eta)/(2*eta)}


def rounded(value):
    if isinstance(value, list):
        return [rounded(x) for x in value]
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    return float(format(value, ".9g"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    table, state, phases_a, phases_b = tomography(cfg)
    data = rounded({"reconstruction": table,
                    "physical_partner": later_partner(cfg, state, phases_a, phases_b)})
    if parser.parse_args().check:
        assert data == json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        print("2213 verified four atomic settings, a physical realization and a late-partner counterexample.")
    else:
        print(json.dumps(data, indent=2))
