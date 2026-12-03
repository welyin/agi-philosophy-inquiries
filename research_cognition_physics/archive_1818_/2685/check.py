"""Reproduce the old contact instrument and compare reversible and published answers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
EYE = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Z = np.diag([1, -1])


def rounded(value):
    return round(float(np.real(value)), 9)


def positive_root(matrix):
    eigenvalues, basis = np.linalg.eigh(matrix)
    return (basis * np.sqrt(np.maximum(eigenvalues, 0))) @ basis.conj().T


def trace_distance(first, second):
    return np.sum(np.abs(np.linalg.eigvalsh(first - second))) / 2


def ket_density(ket):
    return np.outer(ket, ket.conj())


def contact_test(setting, inputs):
    radius = inputs["starting_radius"] * (1 - setting / 2)
    contrast = inputs["anisotropy"][0] * radius
    effect = (EYE + contrast * X) / 2
    yes = positive_root(effect)
    no = positive_root(EYE - effect)
    transfer = np.block([[no, -yes], [yes, no]])
    reflection = transfer.T @ np.kron(Z, EYE) @ transfer
    np.testing.assert_allclose(transfer.T @ transfer, np.eye(4), atol=1e-13)
    np.testing.assert_allclose(reflection[:2, :2], -contrast * X, atol=1e-13)
    overlap = np.sqrt(1 - contrast ** 2)
    np.testing.assert_allclose(reflection[2:, :2], -overlap * EYE, atol=1e-13)

    # Every public branch of the two instruments agrees even with an old partner.
    old = np.array([1, 2j, -1j, 3], dtype=complex) / np.sqrt(15)
    rho_old = ket_density(old)
    output = np.kron(transfer[:, :2], EYE) @ old
    for part, kraus in zip(np.split(output, 2), [no, yes]):
        expected = np.kron(kraus, EYE) @ rho_old @ np.kron(kraus, EYE).conj().T
        np.testing.assert_allclose(ket_density(part), expected, atol=1e-13)

    def delivered(source):
        branches = [m @ source @ m for m in (no, yes)]
        return np.block([[branches[0], np.zeros((2, 2))],
                         [np.zeros((2, 2)), branches[1]]])

    basis_a, basis_b = (ket_density(row) for row in EYE)
    visible_distance = trace_distance(delivered(basis_a), delivered(basis_b))
    np.testing.assert_allclose(visible_distance, overlap)
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    recovered_bell = sum(ket_density(np.kron(m, EYE) @ bell) for m in (no, yes))
    error = trace_distance(recovered_bell, ket_density(bell))
    np.testing.assert_allclose(error, (1 - visible_distance) / 2)
    plus = np.ones(2) / np.sqrt(2)
    coupled = transfer[:, :2] @ plus
    echoed = reflection[:, :2] @ plus
    return {"setting": setting, "contrast": rounded(contrast),
            "old_plus_X_probability_and_flag_energy": rounded(np.vdot(coupled[2:], coupled[2:])),
            "flag_energy_after_answer_phase_and_inverse": rounded(np.vdot(echoed[2:], echoed[2:])),
            "distinguishability_after_orthogonal_export": rounded(visible_distance),
            "optimal_old_probe_and_partner_error": rounded(error)}


def site_exchange(a, b):
    swap = np.zeros((8, 8))
    for word in range(8):
        sites = list(format(word, "03b"))
        sites[a], sites[b] = sites[b], sites[a]
        swap[int("".join(sites), 2), word] = 1
    return swap


def two_contact_delivery(start_radius):
    y_flag = np.array([1, 1j]) / np.sqrt(2)
    encoding = np.kron(y_flag[:, None], EYE)
    def physical_echo(radius):
        effect = (EYE + radius * X) / 2
        yes, no = positive_root(effect), positive_root(EYE - effect)
        visit = np.block([[no, -yes], [yes, no]])
        return visit.T @ np.kron(Z, EYE) @ visit

    second_radius = start_radius / 2
    angle = np.arcsin(start_radius) - np.arcsin(second_radius)
    gate = np.cos(angle) * EYE + 1j * np.sin(angle) * X
    physical = physical_echo(start_radius) @ physical_echo(second_radius)
    np.testing.assert_allclose(physical @ encoding, encoding @ gate, atol=1e-13)
    trial = physical @ encoding[:, 0]
    flip = sum(abs(trial[index]) ** 2 for index in (1, 3))
    np.testing.assert_allclose(flip, (9 - 3 * np.sqrt(5)) / 32, atol=1e-13)
    return {"business_rotation_half_angle": rounded(angle),
            "old_Z_bit_flip_probability_with_flag_returned": rounded(flip)}


def exchange_test(fraction, inputs):
    ab, bc = site_exchange(0, 1), site_exchange(1, 2)
    identity = np.eye(8)
    angle = np.pi * fraction

    def propagate(generator, theta):
        return np.cos(theta) * identity - 1j * np.sin(theta) * generator

    forward = propagate(ab, angle)
    back = propagate(ab, 2 * np.pi - angle)
    answer_flip = propagate(bc, np.pi / 2)
    decoded = 1j * back @ answer_flip @ forward
    np.testing.assert_allclose(decoded, forward.conj().T @ bc @ forward, atol=1e-13)
    source = identity[:, int(inputs["exchange_initial_word"], 2)]
    before = forward @ source
    minus_probability = np.vdot(before, (identity - bc) @ before).real / 2
    np.testing.assert_allclose(minus_probability, np.sin(angle) ** 2 / 2, atol=1e-13)
    overlap = abs(np.trace(bc @ decoded)) / 8
    np.testing.assert_allclose(overlap, 1 - 3 * np.sin(angle) ** 2 / 4)
    excitation = np.diag([word.bit_count() for word in range(8)])
    np.testing.assert_allclose(excitation @ decoded, decoded @ excitation, atol=1e-13)
    return {"angle_over_pi": fraction, "old_antisymmetric_probability": rounded(minus_probability),
            "whole_input_choi_trace_distance_to_zero_setting": rounded(np.sqrt(max(0., 1 - overlap ** 2))),
            "whole_input_choi_overlap": rounded(overlap)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    inputs = json.loads((ROOT / "inputs.json").read_text(encoding="utf8"))
    samples = [contact_test(t, inputs) for t in inputs["coordination_settings"]]
    directions = [exchange_test(f, inputs) for f in inputs["exchange_angles_over_pi"]]
    results = {"round": 2685, "old_model_1085": samples, "old_model_1063": directions,
               "two_original_contact_settings": two_contact_delivery(inputs["starting_radius"]),
               "full_work_block_optimal_recovery_error_after_orthogonal_export": 0.5,
               "positive_exchange_pulse_total_time_in_inverse_g": rounded(5 * np.pi / 2)}
    text = json.dumps(results, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path = ROOT / "results.json"
    if opts.check:
        if json.loads(path.read_text(encoding="utf8")) != results:
            raise SystemExit("saved results differ")
    else:
        path.write_text(text, encoding="utf8")
    print("2685 verified", hashlib.sha256(text.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
