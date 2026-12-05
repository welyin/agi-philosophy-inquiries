"""Receipt tomography, noisy Clifford routes and a late overlap coin."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
I = np.eye(2, dtype=complex)
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
BELL = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)


def address_rotation(unitary):
    return np.array([[np.trace(a @ unitary @ b @ unitary.conj().T).real / 2
                      for b in PAULI] for a in PAULI])


def from_quaternion(quaternion):
    return quaternion[0] * I - 1j * np.einsum("i,ijk->jk", quaternion[1:], PAULI)


def choi_state(unitary, visibility):
    vector = np.kron(I, unitary) @ BELL
    return visibility * np.outer(vector, vector.conj()) + (1 - visibility) * np.eye(4) / 4


def cliffords():
    frames = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            frame = np.eye(3)[list(perm)] @ np.diag(signs)
            if np.linalg.det(frame) > 0:
                frames.append(frame)
    return np.array(frames)


def quaternion_from_frame(frame):
    # For the finite catalogue including exact pi turns, solve the Choi eigenspace.
    symmetric = frame + frame.T
    skew = np.array([frame[2, 1] - frame[1, 2], frame[0, 2] - frame[2, 0],
                     frame[1, 0] - frame[0, 1]])
    projector = np.zeros((4, 4))
    projector[0, 0] = 1 + np.trace(frame)
    projector[0, 1:] = skew
    projector[1:, 0] = skew
    projector[1:, 1:] = symmetric + np.eye(3) * (1 - np.trace(frame))
    return np.linalg.eigh(projector)[1][:, -1]


def probabilities(resource):
    return np.array([[(1 + np.trace(resource @ np.kron(b.T, a)).real) / 2
                      for b in PAULI] for a in PAULI])


def lift_from_probe(probabilities_seen, visibility):
    frame = (2 * probabilities_seen - 1) / visibility
    lift = np.array([max(1., 1 + np.trace(frame)), frame[2, 1] - frame[1, 2],
                     frame[0, 2] - frame[2, 0], frame[1, 0] - frame[0, 1]])
    return lift / np.linalg.norm(lift)


def compose_from_probabilities(left, right, weight, visibility, frames, catalogue):
    q = (1 - weight) * lift_from_probe(left, visibility)
    q += weight * lift_from_probe(right, visibility)
    target_frame = address_rotation(from_quaternion(q / np.linalg.norm(q)))
    weights = (1 + 3 * visibility * np.einsum("ijk,jk->i", frames, target_frame)) / 24
    return np.einsum("i,ijk->jk", weights, catalogue), weights


def reference_mix(left, right, weight):
    block = (1 - weight) * left + weight * right
    singular_left, _, singular_right = np.linalg.svd(block)
    return singular_left @ singular_right


def square_root_coin(draw_source, rng):
    # Stop at the first source head or the first return of a symmetric walk.
    position = calls = 0
    while True:
        position += 2 * int(rng.integers(2)) - 1
        position += 2 * int(rng.integers(2)) - 1
        calls += 1
        if draw_source():
            return 1, calls
        if position == 0:
            return 0, calls


def interference_bias(theta, phi):
    left = np.cos(theta) * I - 1j * np.sin(theta) * PAULI[0]
    right = np.cos(phi) * I - 1j * np.sin(phi) * PAULI[1]
    splitter = np.kron(np.array([[1, 1], [1, -1]]) / np.sqrt(2), I)
    choose_source = np.block([[left, np.zeros_like(I)], [np.zeros_like(I), right]])
    accepted = (splitter @ choose_source @ splitter)[:2, :2]
    probability = float(np.linalg.norm(np.kron(I, accepted) @ BELL)**2)
    assert np.linalg.norm(accepted.conj().T @ accepted - probability * I) < 1e-12
    return probability


def high_visibility_receipts(frames, catalogue):
    cases = 0
    max_error = 0.
    bell_minimum = None
    for visibility in (0.5, 0.875, 0.99):
        cap = min(0.25, (1 - visibility) / (12 * np.sqrt(6) * visibility))
        for angle, phi in ((0.43 * cap, 0.88 * cap), (-0.92 * cap, -0.7 * cap)):
            left = math.cos(angle) * I - 1j * math.sin(angle) * PAULI[0]
            right = math.cos(phi) * I - 1j * math.sin(phi) * PAULI[1]
            input_state = choi_state(left, visibility)
            other_state = choi_state(right, visibility)
            expected = left
            for other in (right, I):
                source_lift = lift_from_probe(probabilities(input_state), visibility)
                other_lift = lift_from_probe(probabilities(other_state), visibility)
                q = source_lift + other_lift
                q /= np.linalg.norm(q)
                assert np.linalg.norm(q[1:]) < cap
                frame = address_rotation(from_quaternion(q))
                weights = (1 + 3 * visibility / (1 - visibility) *
                           np.einsum("ijk,jk->i", frames, frame - np.eye(3))) / 24
                assert 1 / 48 <= weights.min() <= weights.max() <= 1 / 16
                input_state = (visibility * choi_state(I, 1) +
                               (1 - visibility) * np.einsum("i,ijk->jk", weights, catalogue))
                expected = reference_mix(expected, other, 0.5)
                max_error = max(max_error, np.linalg.norm(input_state - choi_state(expected, visibility)))
                other_state = choi_state(I, visibility)
                cases += 1
            partial_transpose = input_state.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
            smallest = np.linalg.eigvalsh(partial_transpose)[0]
            assert abs(smallest - (1 - 3 * visibility) / 4) < 1e-12
            if visibility == 0.5:
                bell_minimum = round(float(smallest), 10)
    assert max_error < 1e-12
    return {"native_address_cases": cases, "maximum_error_12dp": round(float(max_error), 12),
            "bell_partial_transpose_min_at_half": bell_minimum}


def run():
    visibility = SPEC["visibility"]
    frames = cliffords()
    catalogue = np.array([choi_state(from_quaternion(quaternion_from_frame(frame)), 1)
                          for frame in frames])
    first_moment = np.linalg.norm(frames.mean(axis=0))
    rows = frames.reshape(24, 9)
    second_moment = np.linalg.norm(rows.T @ rows / 24 - np.eye(9) / 3)
    assert first_moment < 1e-12 and second_moment < 1e-12
    rng = np.random.default_rng(SPEC["seed"])
    max_error = 0.
    least_weight = 1.
    cases = 0
    for theta, phi, weight in itertools.product(SPEC["source_angles"], SPEC["station_angles"],
                                                (0.0, 0.25, 0.5, 1.0)):
        left = math.cos(theta) * I - 1j * math.sin(theta) * PAULI[0]
        right = math.cos(phi) * I - 1j * math.sin(phi) * PAULI[1]
        probes = [probabilities(choi_state(source, visibility)) for source in (left, right, I)]
        first_state, w1 = compose_from_probabilities(*probes[:2], weight, visibility,
                                                     frames, catalogue)
        next_state, w2 = compose_from_probabilities(probabilities(first_state), probes[2],
                                                    0.5, visibility, frames, catalogue)
        ideal = reference_mix(reference_mix(left, right, weight), I, 0.5)
        wanted = choi_state(ideal, visibility)
        # The comparison on a Bell input is complete for the address channel.
        max_error = max(max_error, np.linalg.norm(next_state - wanted),
                        abs(w1.sum() - 1), abs(w2.sum() - 1))
        least_weight = min(least_weight, w1.min(), w2.min())
        cases += 1
    assert max_error < 1e-12 and least_weight >= (1 - 3 * visibility) / 24 - 1e-13
    examples = []
    measured_bias = interference_bias(SPEC["source_angles"][0], SPEC["station_angles"][-1])
    for bias in [*SPEC["walk_probabilities"], measured_bias]:
        count = SPEC["samples_per_probability"]
        sample = [square_root_coin(lambda: rng.random() < bias, rng) for _ in range(count)]
        mean, calls = np.mean(sample, axis=0)
        # The finite partial sum has deterministic omitted mass <= (1-p)^(N+1).
        horizon = 128
        coeff = math.comb
        exact_partial = 1 - sum(coeff(2*k, k) / ((2*k-1)*4**k) * (1-bias)**k
                                for k in range(1, horizon+1))
        assert abs(exact_partial - math.sqrt(bias)) <= (1-bias)**(horizon+1) + 2e-15
        assert abs(mean - math.sqrt(bias)) < 0.025
        examples.append({"p": round(bias, 10), "target": round(math.sqrt(bias), 8),
                         "observed": round(mean, 8), "mean_calls": round(calls, 8)})
    return {"round": 2714, "two_generation_choi_cases": cases,
            "receipt_and_weight_error_12dp": round(float(max_error), 12),
            "least_weight": round(float(least_weight), 10),
            "fixed_frame_moments_verified": True, "root_coin": examples,
            "late_joint_source_bias": round(measured_bias, 10),
            "high_visibility": high_visibility_receipts(frames, catalogue)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    checking = cli.parse_args().check
    result = run()
    file = HERE / "results.json"
    if checking:
        assert json.loads(file.read_text(encoding="utf-8")) == result
    else:
        file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("2714 verified", hashlib.sha256(file.read_bytes()).hexdigest()[:12])
