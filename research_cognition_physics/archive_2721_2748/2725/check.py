"""Regional count, public ternary record, and reference-preserving delivery."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))


def pulse(word, edges):
    phase = 1.0 + 0j
    for left, right in edges:
        if ((word >> left) ^ (word >> right)) & 1:
            word ^= (1 << left) | (1 << right)
            phase *= -1j
    return word, phase


def make_route():
    edges = SPEC["crossed_edges"]
    for initial in range(64):
        final, _ = pulse(initial, edges)
        q0 = (initial >> 4).bit_count()
        q1 = (final >> 4).bit_count()
        delta_left = (final & 15).bit_count() - (initial & 15).bit_count()
        assert q1 - q0 == -delta_left
    route = np.zeros((6, 6), dtype=complex)
    for rail in range(6):
        target, phase = pulse(1 << rail, edges)
        route[target.bit_length() - 1, rail] = phase
    assert np.allclose(route.conj().T @ route, np.eye(6))
    return route


def one_setting(error, route):
    pointer = np.sqrt([1 - error, error / 2, error / 2])
    occupied = [0, 0, 0, 0, 1, 1]
    operators = np.zeros((3, 6, 6), dtype=complex)
    for rail, qin in enumerate(occupied):
        ready = np.roll(pointer, -qin)
        for target, qout in enumerate(occupied):
            operators[:, target, rail] += route[target, rail] * np.roll(ready, qout)
    recovered = [route.conj().T @ operator for operator in operators]
    assert np.allclose(sum(k.conj().T @ k for k in recovered), np.eye(6))
    wanted = (0, 0, 1, 1, 2, 2)
    for i, group in enumerate(wanted):
        for j, other in enumerate(wanted):
            eij = np.eye(6)[:, i:i+1] @ np.eye(6)[j:j+1, :]
            for label, k in enumerate(recovered):
                actual = k @ eij @ k.conj().T
                weight = pointer[(label-group) % 3] * pointer[(label-other) % 3]
                assert np.allclose(actual, weight * eij)
    # Choi state on the full unknown cargo (a pair of payload rails in each route).
    phi = (np.eye(6) / math.sqrt(6)).reshape(-1)
    ideal = np.outer(phi, phi)
    output = np.zeros_like(ideal, dtype=complex)
    for k in recovered:
        vec = (k / math.sqrt(6)).reshape(-1)
        output += np.outer(vec, vec.conj())
    trace_distance = np.sum(abs(np.linalg.eigvalsh(output - ideal))) / 2
    correct = sum(np.linalg.norm(recovered[wanted[i]][:, i])**2 for i in range(6)) / 6
    optimum = 1 - (math.sqrt(1-error) + math.sqrt(2*error))**2/3
    assert np.isclose(correct, 1 - error) and np.isclose(trace_distance, optimum)
    return {"max_error": error, "correct": round(float(correct), 10),
            "reference_trace_distance": round(max(0.0, float(trace_distance)), 10)}


def random_instrument_checks():
    rng = np.random.default_rng(2725)
    for _ in range(64):
        block, _ = np.linalg.qr(rng.normal(size=(18, 6)) + 1j*rng.normal(size=(18, 6)))
        operators = block.reshape(3, 6, 6)
        cols = [0, 2, 4]
        prob = np.sum(np.abs(operators[:, :, cols])**2, axis=1)
        actual = sum(abs(sum(k[j,j] for j in cols))**2 for k in operators)/9
        upper = np.sum(np.sum(np.sqrt(prob),axis=1)**2)/9
        mean_error = 1 - np.mean(np.diag(prob))
        symmetric = (math.sqrt(1-mean_error) + math.sqrt(2*mean_error))**2/3
        assert actual <= upper+1e-12 and upper <= symmetric+1e-12
    return 64


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    route = make_route()
    result = {"round": 2725, "native_occupation_words": 64, "operator_basis_per_outcome": 36,
              "arbitrary_instrument_examples": random_instrument_checks(),
              "ternary_current": [one_setting(e, route) for e in SPEC["errors"]]}
    raw = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode()
    dest = HERE / "results.json"
    if opts.check:
        assert dest.read_bytes() == raw
    else:
        dest.write_bytes(raw)
    print("2725 verified", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
