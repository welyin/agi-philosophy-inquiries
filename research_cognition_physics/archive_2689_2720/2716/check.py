"""A finite phase-program alphabet with late integer-word choices."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
X = np.array([[0, 1], [1, 0]], dtype=complex)


def phase_bit(theta, frequency):
    return np.array([1., np.exp(2j * frequency * theta)]) / np.sqrt(2)


def acceptable_kraus(program):
    # A fresh program, the CNOT from the customer's qubit, then the zero receipt.
    cnot = np.eye(4, dtype=complex)
    cnot[2:, 2:] = X
    embedding = np.kron(np.eye(2), program[:, None])
    return (cnot @ embedding)[::2]


def run():
    rng = np.random.default_rng(SPEC["seed"])
    basis = np.array([1., np.sqrt(2)])
    payload = rng.normal(size=4) + 1j * rng.normal(size=4)
    payload /= np.linalg.norm(payload)
    largest_error = 0.
    smallest_probability = 1.
    trials = 0
    for theta in SPEC["source_angles"]:
        stocks = [phase_bit(theta, beta) for beta in basis]
        for orders in SPEC["signed_words"]:
            address_and_partner = payload.copy()
            for multiplicity, original in zip(orders, stocks):
                program = original if multiplicity >= 0 else X @ original
                kraus = np.kron(acceptable_kraus(program), np.eye(2))
                for _ in range(abs(multiplicity)):
                    address_and_partner = kraus @ address_and_partner
            probability = np.linalg.norm(address_and_partner)**2
            expected_probability = 0.5 ** sum(abs(int(k)) for k in orders)
            frequency = np.dot(orders, basis)
            desired = np.kron(np.diag([1., np.exp(2j * frequency * theta)]),
                              np.eye(2)) @ payload
            delivered = address_and_partner / np.sqrt(probability)
            state_error = np.linalg.norm(np.outer(delivered, delivered.conj()) -
                                         np.outer(desired, desired.conj()))
            largest_error = max(largest_error, abs(expected_probability - probability), state_error)
            smallest_probability = min(smallest_probability, probability)
            trials += 1
    assert largest_error < 1e-12
    ranks = []
    for depth in SPEC["dyadic_depths"]:
        count = 2**depth
        k = np.arange(count)
        # All lifts theta + pi*j have identical primitive character exp(2i theta).
        matrix = np.exp(2j * np.pi * np.outer(k, k) / count) / np.sqrt(count)
        assert np.linalg.norm(matrix.conj().T @ matrix - np.eye(count)) < 1e-12
        ranks.append([depth, int(np.linalg.matrix_rank(matrix))])
    approximation = []
    for bound in SPEC["bounds"]:
        gap, first, second = min((abs(a + b * basis[1] - 0.5), a, b)
                                 for a in range(-bound, bound + 1)
                                 for b in range(-bound, bound + 1))
        approximation.append({"bound": bound, "word": [first, second], "gap": round(gap, 10)})
    return {"round": 2716, "late_entangled_requests": trials,
            "max_error_12dp": round(float(largest_error), 12),
            "lowest_example_receipt": round(float(smallest_probability), 12),
            "dyadic_character_ranks": ranks, "nearest_half_in_dense_alphabet": approximation}


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--check", action="store_true")
    check = arg.parse_args().check
    result = run()
    path = HERE / "results.json"
    if check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("2716 verified", hashlib.sha256(path.read_bytes()).hexdigest()[:12])
