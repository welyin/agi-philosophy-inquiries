"""Evaluate real Bell branch routing, probe effects, and a direct three-qubit reader."""
import argparse
import json
from itertools import permutations
from pathlib import Path

import numpy as np


I = np.eye(2, dtype=complex)
PAULI = [I[::-1], np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
BELL = np.eye(2).reshape(-1) / np.sqrt(2)
FRAME = np.column_stack([np.kron(I, u) @ BELL for u in (I, *(1j * s for s in PAULI))])


def close(a, b):
    return np.allclose(a, b, atol=2e-13, rtol=0)


def eigenket(axis, sign):
    projector = (I + sign * PAULI[axis]) / 2
    return np.linalg.eigh(projector)[1][:, -1]


def unitary(q):
    return q[0] * I + 1j * sum(x * s for x, s in zip(q[1:], PAULI))


def routes(q):
    # Sum the two-outcome probe effects weighted by actual Bell and slot amplitudes.
    connection = np.kron(I, unitary(q)) @ BELL
    effect = np.zeros((2, 2), complex)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        for sign in (-1, 1):
            quiz = (I + sign * PAULI[i]) / 2
            for send, receive, left_sign in [(j, k, -1), (k, j, 1)]:
                full = np.kron(eigenket(send, sign), connection).reshape(4, 2)
                neutral = BELL.conj() @ full
                assert close(np.vdot(neutral, neutral), 0.25)
                lhs = abs(np.vdot(eigenket(receive, left_sign), neutral))**2
                effect += (lhs / 6) * quiz
    return effect


def apparatus():
    a = np.zeros((8, 8), complex)
    for j, s in enumerate(PAULI, start=1):
        transition = np.outer(FRAME[:, 0], FRAME[:, j].conj())
        a += np.kron(transition + transition.conj().T, s)
    return (np.eye(8) + a / np.sqrt(3)) / 2


def projective_direction(q):
    return sum(x * s for x, s in zip(q[1:], PAULI))


def joint_effect(q, f):
    state = np.kron(I, unitary(q)) @ BELL
    embed = np.kron(state[:, None], I)
    return embed.conj().T @ f @ embed


def run():
    f = apparatus()
    spectrum = np.linalg.eigvalsh(f)
    assert close(spectrum, [0, 0, .5, .5, .5, .5, 1, 1])
    assert close(FRAME.conj().T @ FRAME, np.eye(4))
    rng = np.random.default_rng(2693)
    qs = rng.normal(size=(56, 4))
    qs /= np.linalg.norm(qs, axis=1)[:, None]
    qs = np.vstack([np.eye(4), qs, -qs])
    max_error = 0.0
    for q in qs:
        old = routes(q)
        newer = joint_effect(q, f)
        delta = projective_direction(q) * q[0]
        e = max(np.linalg.norm(old - (I / 8 + delta / 12)),
                np.linalg.norm(newer - (I / 2 + delta / np.sqrt(3))))
        assert e < 2e-13
        max_error = max(max_error, e)
    # Recover a probe's untouched Bell partner's subnormalized state for the true routing read.
    q = np.array([np.cos(.4), 0, np.sin(.4), 0])
    oracle = (I / 8 + q[0] * projective_direction(q) / 12).T / 2
    remote = np.zeros((2, 2), complex)
    for i, j, k in permutations(range(3)):
        cyclic = j == (i + 1) % 3
        for sign in (-1, 1):
            sent = eigenket(j, sign)
            left = eigenket(k, -1 if cyclic else 1)
            born = abs(np.vdot(left, unitary(q) @ sent))**2 / 4
            ket = eigenket(i, sign).conj() / np.sqrt(2)
            remote += (born / 6) * np.outer(ket, ket.conj())
    assert close(remote, oracle)
    qr = np.r_[q[0], -q[1:]]
    return {"round": 2693, "quaternion_settings": len(qs),
            "direct_effect_spectrum": [round(float(x) + 0.0, 10) for x in spectrum],
            "max_effect_operator_residual": round(float(max_error), 12),
            "angle_parameter": 0.4,
            "inverse_pair_original_receipt_difference": round(float(np.linalg.norm(routes(q) - routes(qr), 2)), 10),
            "inverse_pair_full_joint_difference": round(float(np.linalg.norm(joint_effect(q, f) - joint_effect(qr, f), 2)), 10),
            "direct_worst_axis_gain": round(float(1 / np.sqrt(3)), 10),
            "original_menu_worst_axis_gain": round(1 / 12, 10),
            "bell_partner_conditional_state_residual": round(float(np.linalg.norm(remote - oracle)), 12)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    result = run()
    path = Path(__file__).with_name("results.json")
    if checking:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("2693 verified", result["quaternion_settings"], result["inverse_pair_original_receipt_difference"])
