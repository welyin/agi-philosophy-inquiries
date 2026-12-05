"""Independent audit of time-ordered tags by six-port energy-conserving networks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-12, rtol=2e-12)


def pair(i, j, rotation):
    whole = np.eye(6, dtype=complex)
    whole[np.ix_([i, j], [i, j])] = rotation
    return whole


def tag(i, store, phase, acquire=False):
    transfer = pair(i, store, [[0, -1j], [-1j, 0]])
    marker = np.eye(6, dtype=complex)
    if acquire:
        marker *= 0
    marker[store, store] = phase
    return transfer.conj().T @ marker @ transfer


def route(choice):
    splitter = pair(0, 1, np.array([[1, 1], [1, -1]]) / np.sqrt(2))
    selector = pair(1, 2, [[0, 1], [1, 0]]) if choice else np.eye(6)
    return splitter, selector @ splitter.conj().T, splitter @ selector.conj().T


def program(choice, phase_a, phase_b, acquire=False):
    first, middle, last = route(choice)
    return last @ tag(1, 4, phase_b, acquire) @ middle @ tag(0, 3, phase_a, acquire) @ first


def fringe(amp, port):
    ref = np.eye(6)[5]
    basis = np.eye(6)[port]
    result = []
    for chi in [0, np.pi / 2]:
        plus = (ref + np.exp(1j*chi) * basis) / np.sqrt(2)
        minus = (ref - np.exp(1j*chi) * basis) / np.sqrt(2)
        result.append(abs(np.vdot(plus, amp))**2 - abs(np.vdot(minus, amp))**2)
    return complex(*result)


def run():
    eye = np.eye(6, dtype=complex)
    e0, ref = eye[:, 0], eye[:, 5]
    initial = (e0 + ref) / np.sqrt(2)
    rng = np.random.default_rng(2758)
    max_global = 0
    rows = []
    for choice in (0, 1):
        actual = program(choice, 1, 1, acquire=True) @ e0
        for s, t in [(1j, 1j), (-1, -1j), (np.exp(0.8j), np.exp(-0.7j))]:
            amplitudes = []
            for a, b in [(s,t), (s,1), (1,t), (1,1)]:
                u = program(choice, a, b)
                close(u.conj().T @ u, eye)
                out = u @ e0
                close(out[3:5], [0, 0])
                coherent = u @ initial
                reconstructed = np.array([fringe(coherent, k) for k in range(3)])
                close(out[:3], reconstructed)
                amplitudes.append(reconstructed)
            joint = (amplitudes[0] - amplitudes[1] -
                     amplitudes[2] + amplitudes[3]) / ((s-1)*(t-1))
            close(joint, actual[:3])
            all_code = program(choice, 1, t) @ program(choice, 1, 1).conj().T @ program(choice, s, 1)
            close(all_code, program(choice, s, t))
        for phase in np.exp(1j * rng.uniform(-np.pi, np.pi, 15)):
            for a, b in [(phase, 1), (1, phase)]:
                x, y = program(0, a, b), program(1, a, b)
                close(x @ e0, y @ e0)
                close(x @ ref, y @ ref)
                max_global = max(max_global, np.linalg.norm((x-y)[:3, :3], 2))
        ret = abs(np.vdot(e0, program(choice, 1j, 1j) @ e0))**2
        rows.append({"interior_variant": choice, "double_receipt": round(float(np.vdot(actual, actual).real), 8),
                     "joint_receipt_and_return": round(float(abs(actual[0])**2), 8),
                     "two_tag_return": round(float(ret), 8)})
    assert max_global > 1.8
    assert [r["double_receipt"] for r in rows] == [0.25, 0.0]
    assert [r["joint_receipt_and_return"] for r in rows] == [0.125, 0.0]
    assert [r["two_tag_return"] for r in rows] == [0.0, 0.5]
    return {"checks": "PASS", "rows": rows,
            "independent_test": "one-excitation fringe plus actual two intermediate energy projections",
            "single_tag_complete_three_mode_inputs_distinguish": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    binary = (json.dumps(run(), indent=2) + "\n").encode()
    if args.check:
        assert path.read_bytes() == binary
    else:
        with path.open("xb") as file:
            file.write(binary)
    print("2758 independent verified", hashlib.sha256(binary).hexdigest()[:12])
