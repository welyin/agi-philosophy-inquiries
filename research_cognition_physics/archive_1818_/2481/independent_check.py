"""Finite conserved work ladder for a position-phase readout of a tunnelling source."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def sine_packet(length):
    angle = math.pi / (length + 1)
    eta = np.zeros(length + 2)
    eta[1:-1] = math.sqrt(2 / (length + 1)) * np.sin(angle * np.arange(1, length + 1))
    return eta


def physical_and_target(packet, angle):
    levels = len(packet)
    swap = np.arange(2 * levels).reshape(2, levels)
    swap[0, 1:] = np.arange(levels, 2 * levels - 1)
    swap[1, :-1] = np.arange(1, levels)
    perm = swap.ravel()
    assert np.array_equal(perm[perm], np.arange(2 * levels))
    energy = np.add.outer(np.arange(2), np.arange(levels)).ravel()
    assert np.array_equal(energy[perm], energy)
    encoded = np.kron(np.eye(2), packet[:, None]).astype(complex)
    c, v = math.cos(angle), 1j * math.sin(angle)
    physical = c * encoded + v * encoded[perm]
    intended = c * encoded + v * encoded[:, ::-1]
    result = []
    for bright in (physical, intended):
        piece = np.zeros((4 * levels, 4), complex)
        piece[:2 * levels, :2], piece[2 * levels:, 2:] = encoded, bright
        np.testing.assert_allclose(piece.conj().T @ piece, np.eye(4), atol=3e-14)
        result.append(piece)
    return result


def observables(isometry, sign, bright_only=False):
    src = np.array([1., sign]) / math.sqrt(2)
    path = np.array([0., 1.]) if bright_only else np.ones(2) / math.sqrt(2)
    result = (isometry @ np.kron(path, src)).reshape(2, 2, -1)
    flip = np.einsum("s,psn->pn", np.array([1., -sign]) / math.sqrt(2), result)
    return 2 * np.vdot(result[0], result[1]), float(np.vdot(flip, flip).real)


def check(length, angle):
    eta = sine_packet(length)
    k = math.pi / (length + 1)
    c1 = math.cos(k)
    c2 = math.cos(2 * k) + 2 * math.sin(k) ** 2 / (length + 1)
    np.testing.assert_allclose([eta[:-1] @ eta[1:], eta[:-2] @ eta[2:]],
                               [c1, c2], atol=2e-14)
    actual, ideal = physical_and_target(eta, angle)
    source_energy_gain = []
    battery_energy_gain = []
    baseline = float((eta**2) @ np.arange(len(eta)))
    for start in (0, 1):
        # Both logical arms are occupied; the source starts at a known energy in this control.
        launched = np.kron(np.ones(2) / math.sqrt(2), np.eye(2)[start])
        population = abs((actual @ launched).reshape(2, 2, -1))**2
        source_energy_gain.append(float(population[:, 1, :].sum() - start))
        battery_energy_gain.append(float(population.sum(axis=(0, 1)) @ np.arange(len(eta))
                                         - baseline))
    target_gain = math.sin(angle)**2 * np.array([1, -1]) / 2
    np.testing.assert_allclose(source_energy_gain, target_gain, atol=3e-14)
    np.testing.assert_allclose(battery_energy_gain, -target_gain, atol=3e-14)
    for sign in (-1, 1):
        v, _ = observables(actual, sign)
        _, f = observables(actual, sign, True)
        assert abs(v - (math.cos(angle) + 1j * sign * c1 * math.sin(angle))) < 3e-14
        assert abs(f - math.sin(angle)**2 * (1 - c2) / 2) < 3e-14
    joint = float(np.linalg.norm(actual - ideal, ord=2))
    assert abs(joint - 2 * abs(math.sin(angle)) * math.sin(k / 2)) < 3e-14
    # Remove only energy coherences from the same work packet; retain energies and all probabilities.
    incoherent = []
    for sign in (-1, 1):
        values = []
        for n, weight in enumerate(eta**2):
            if weight == 0:
                continue
            atom = np.zeros_like(eta)
            atom[n] = 1
            isometry, _ = physical_and_target(atom, angle)
            values.append(weight * observables(isometry, sign)[0])
        incoherent.append(sum(values))
    assert abs(incoherent[0] - incoherent[1]) < 3e-14
    return {"interior_occupied_levels": length, "work_band_over_2J": length + 1,
            "mean_work_level_over_2J": round(float((eta**2) @ np.arange(len(eta))), 10),
            "bright_angle_rad": round(angle, 10), "c1": round(c1, 10), "c2": round(c2, 10),
            "ramsey_imaginary_half_contrast": round(c1 * math.sin(angle), 10),
            "source_energy_gain_in_2J_ground_or_excited_control": np.round(source_energy_gain, 10).tolist(),
            "work_store_energy_gain_in_2J_ground_or_excited_control": np.round(battery_energy_gain, 10).tolist(),
            "wrong_final_source_position_on_bright": round(math.sin(angle)**2 * (1 - c2)/2, 10),
            "joint_isometry_norm_error_with_work_and_any_partner": round(joint, 10),
            "reduced_uniform_trace_distance_bound": round(1 - c2, 10),
            "contrast_after_dephasing_initial_work_packet": 0.}


def calculate():
    return {"round": 2481, "examples": [check(l, a) for l, a in
            [(3, math.pi/2), (7, math.pi/2), (31, math.pi/2), (63, math.pi/2), (31, .32)]]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = json.dumps(calculate(), indent=2) + "\n"
    target = HERE / "independent_results.json"
    if args.check:
        assert target.read_text(encoding="utf-8") == text
    else:
        target.write_text(text, encoding="utf-8")
    print("2481 independent", hashlib.sha256(text.encode()).hexdigest()[:12])
