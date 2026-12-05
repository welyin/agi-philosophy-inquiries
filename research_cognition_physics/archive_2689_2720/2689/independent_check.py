"""Independent test of physical receivers, finite launch axes and all Bell records."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


IDENTITY = np.eye(2, dtype=complex)
HADAMARD = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
X = IDENTITY[::-1].copy()
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1.0, -1.0])
PAULI = np.array([X, Y, Z])


def unit(vector):
    return vector / np.linalg.norm(vector)


def rotation(axis, angle):
    generator = np.einsum("a,aij->ij", unit(np.asarray(axis, dtype=float)), PAULI)
    return np.cos(angle / 2) * IDENTITY - 1j * np.sin(angle / 2) * generator


def launch(axis):
    observable = np.einsum("a,aij->ij", axis, PAULI)
    return np.linalg.eigh(observable)[1][:, -1, None]


def readout_for(first, second):
    difference = first @ first.conj().T - second @ second.conj().T
    basis = np.linalg.eigh(difference)[1][:, ::-1]
    return basis.conj().T


def bell_station(data_with_partner, program):
    # Input axes: address, sender program half, downstream half, old partner.
    station = np.einsum("sr,ad->sadr", data_with_partner, program)
    station[1] = station[1, ::-1].copy()  # CNOT, address controls sender half
    return np.einsum("vs,sadr->vadr", HADAMARD, station)


def cargo_probabilities(branches, receiver_basis):
    # Start with one item at origin and two empty receipt units. A full
    # three-unit permutation acts on all cargo words, including unused ones.
    amplitudes = branches.copy()
    amplitudes[0, 0] = receiver_basis @ branches[0, 0]
    # Axes: both Bell bits, decoded address bit, old partner, source, left, right.
    cargo = np.zeros((*amplitudes.shape, 2, 2, 2), dtype=complex)
    cargo[..., 1, 0, 0] = amplitudes
    # Only the neutral Bell tag permits shipment. Each rejected tag retains
    # the cargo in the source slot and its address/old partner in that branch.
    zero, one = cargo[0, 0, 0], cargo[0, 0, 1]
    zero[:] = zero.swapaxes(-3, -2).copy()
    one[:] = one.swapaxes(-3, -1).copy()
    source = np.sum(abs(cargo[..., 1, 0, 0])**2, axis=(2, 3))
    np.testing.assert_allclose(source, [[0, .25], [.25, .25]], atol=2e-14)
    return np.sum(abs(cargo[..., 0, 1, 0])**2, axis=(2, 3))


def program_for(gate):
    return gate.T / np.sqrt(2)


def left_score(gate, state, readout):
    branches = bell_station(state, program_for(gate))
    return float(cargo_probabilities(branches, readout)[0, 0])


def two_axis_gap(first_gate, second_gate, axes):
    gaps = []
    for axis in axes:
        state = launch(axis)
        readout = readout_for(first_gate @ state, second_gate @ state)
        gaps.append(abs(left_score(first_gate, state, readout) -
                        left_score(second_gate, state, readout)))
    return max(gaps)


def verify():
    generator = np.random.default_rng(2689)
    examples = 80
    max_calibration_error = 0.0
    x_axis, z_axis = np.eye(3)[[0, 2]]
    for _ in range(examples):
        u, v, g, h = [rotation(generator.normal(size=3), generator.uniform(-np.pi, np.pi))
                      for _ in range(4)]
        data = unit(generator.normal(size=(2, 3)) + 1j * generator.normal(size=(2, 3)))
        basis = rotation(generator.normal(size=3), generator.uniform(-np.pi, np.pi))
        program = program_for(u)
        tagged = bell_station(data, program)
        for s in range(2):
            for a in range(2):
                expected = (u @ np.linalg.matrix_power(X, a) @
                            np.linalg.matrix_power(Z, s) @ data) / 2
                np.testing.assert_allclose(tagged[s, a], expected, atol=2e-14)
        # g after, h before the unknown handoff. Adjusting and undoing a
        # prepared program uses only known local gates, independent of u.
        moved = h.T @ program @ g.T
        np.testing.assert_allclose(moved, program_for(g @ u @ h), atol=2e-14)
        original = h.conj() @ moved @ g.conj()
        np.testing.assert_allclose(bell_station(data, original), tagged, atol=2e-14)
        original_left = cargo_probabilities(tagged, basis)
        compensated_left = cargo_probabilities(
            bell_station(data, program @ g.T), basis @ g.conj().T)
        np.testing.assert_allclose(compensated_left, original_left, atol=2e-14)
        np.testing.assert_allclose(np.sum(abs(tagged)**2, axis=(2, 3)), 0.25, atol=2e-14)

        axes = [unit(generator.normal(size=3)) for _ in range(2)]
        angle = np.arccos(np.clip(abs(np.dot(*axes)), 0, 1))
        ideal_gap = np.sqrt(max(0.0, 1 - abs(np.trace(u.conj().T @ v))**2 / 4))
        d2 = two_axis_gap(u, v, axes)
        assert np.sin(angle / 2) * ideal_gap / 4 - 1e-12 <= d2 <= ideal_gap / 4 + 1e-12
        overlap_gaps = [np.sqrt(max(0.0, 1 - abs(np.vdot(u @ launch(axis),
                                                   v @ launch(axis)))**2)) / 4 for axis in axes]
        max_calibration_error = max(max_calibration_error, abs(max(overlap_gaps) - d2))
    assert max_calibration_error < 2e-13

    sharp = []
    for alpha in (0.0, np.pi / 6, np.pi / 3, np.pi / 2):
        axes = [z_axis, np.array([np.sin(alpha), 0, np.cos(alpha)])]
        bisector = unit(axes[0] + axes[1])
        delta = 1.2
        low = two_axis_gap(IDENTITY, rotation(bisector, delta), axes)
        high = two_axis_gap(IDENTITY, rotation([0, 1, 0], delta), axes)
        full_gap = abs(np.sin(delta / 2)) / 4
        np.testing.assert_allclose(low / full_gap, np.sin(alpha / 2), atol=2e-14)
        np.testing.assert_allclose(high / full_gap, 1, atol=2e-14)
        sharp.append([round(float(alpha), 9), round(low / full_gap, 9), round(high / full_gap, 9)])
    blind = two_axis_gap(IDENTITY, Z, [z_axis])
    visible = two_axis_gap(IDENTITY, Z, [x_axis])
    np.testing.assert_allclose([blind, visible], [0, .25], atol=1e-14)
    return {
        "round": 2689, "seed": 2689, "random_device_pairs": examples,
        "branches_per_experiment": 4, "untouched_partner_dimension": 3,
        "all_shots_max_abs_error": round(max_calibration_error, 12),
        "sharp_ratios": sharp, "sharp_columns": ["acute_angle_rad", "same_bisector", "normal_to_both"],
        "one_axis_failure_contrast": [round(blind, 9), round(visible, 9)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    results = verify()
    path = Path(__file__).with_name("independent_results.json")
    if checking:
        assert results == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("2689 independent PASS", hashlib.sha256(path.read_bytes()).hexdigest()[:12])
