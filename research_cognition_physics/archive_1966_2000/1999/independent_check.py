"""Round 1999: public trine pages, correction, and the original two-leaf birth."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1])
BELL = np.array([1, 0, 0, 1], dtype=complex) / math.sqrt(2)
VECTORS = [np.array(v) for v in [(1, 0), (.5, math.sqrt(.75)), (.5, -math.sqrt(.75))]]
BIRTH = np.array([[1, 0], [0, -1], [0, 1], [1, 0]], dtype=complex) / math.sqrt(2)


def projector(vector):
    return np.outer(vector, vector.conj())


def rounded(value):
    return round(float(value), 10) + 0.0


def sharp_disagreement():
    forbidden = [I - projector(v) for v in VECTORS]
    total = np.zeros_like(I)
    errors = np.zeros(2)
    disagreement = 0.0
    for i, first in enumerate(forbidden):
        for j, second in enumerate(forbidden):
            if i == j:
                continue
            eigenvalues, vectors = np.linalg.eigh(first + second)
            assert np.allclose(eigenvalues, [.5, 1.5])
            effect = projector(vectors[:, 0]) / 3
            total += effect
            disagreement += np.trace(effect).real / 2
            errors += np.array([np.trace(p @ effect).real for p in (first, second)]) / 3
    assert np.allclose(total, I) and np.allclose(errors, [1/6, 1/6])
    assert math.isclose(disagreement, 3 * sum(errors))
    return {"left_and_right_forbidden_rates": [rounded(x) for x in errors],
            "disagreements_on_mixed_qubit": rounded(disagreement)}


def check_birth():
    def leaves(rho):
        both = (BIRTH @ rho @ BIRTH.conj().T).reshape(2, 2, 2, 2)
        return np.trace(both, axis1=1, axis2=3), np.trace(both, axis1=0, axis2=2)

    forbidden = [I - projector(v) for v in VECTORS]
    for rho in forbidden + [(I + Y) / 2, (I - Y) / 2]:
        signal = np.trace(rho @ Y).real
        left, right = leaves(rho)
        assert np.allclose(left, (I + signal * Y) / 2)
        assert np.allclose(right, (I - signal * Y) / 2)

    # Read the right leaf in the original Z basis. The unknown reference is untouched.
    recovery = [BIRTH.reshape(2, 2, 2)[:, b, :] for b in (0, 1)]
    assert np.allclose(recovery[0], I / math.sqrt(2))
    assert np.allclose(recovery[1], -1j * Y / math.sqrt(2))
    for unitary, branch in zip((I, 1j * Y), recovery):
        assert np.allclose(np.kron(unitary @ branch, I) @ BELL, BELL / math.sqrt(2))
    return {"single_leaf_forbidden_rate": rounded(1 / 3),
            "right_Z_delivery_branches": [.5, .5]}


def sharp_instrument(e):
    high = 2 / 3 - e
    low = e
    effects, restored_weights = [], []
    choi = np.zeros((4, 4), dtype=complex)
    sampled_error = 0
    for v in VECTORS:
        p = projector(v)
        q = I - p
        kraus = math.sqrt(high) * p + math.sqrt(low) * q
        effect = kraus.conj().T @ kraus
        effects.append(effect)
        sampled_error += np.trace(q @ effect).real / 3
        candidate = np.kron(kraus, I) @ BELL
        choi += projector(candidate)
        weight = min(high, low)
        if weight > 0:
            undo = math.sqrt(weight) * (p / math.sqrt(high) + q / math.sqrt(low))
            assert np.allclose(undo @ kraus, math.sqrt(weight) * I)
            assert np.linalg.eigvalsh(undo.conj().T @ undo).max() <= 1 + 1e-12
        restored_weights.append(weight)
    assert np.allclose(sum(effects), I)
    assert math.isclose(sampled_error, e, abs_tol=1e-12)
    bell_basis = np.stack([np.kron(pauli, I) @ BELL for pauli in (I, X, Y, Z)], axis=1)
    spectrum = bell_basis.conj().T @ choi @ bell_basis
    fidelity = (1 + math.sqrt(3 * e * (2 - 3 * e))) / 2
    expected = [fidelity, (1 - fidelity) / 2, 0, (1 - fidelity) / 2]
    assert np.allclose(spectrum, np.diag(expected))
    distance = sum(abs(np.linalg.eigvalsh(choi - projector(BELL)))) / 2
    assert math.isclose(distance, 1 - fidelity, abs_tol=1e-12)
    return {"forbidden_rate": rounded(e), "Bell_fidelity": rounded(fidelity),
            "half_diamond_to_identity": rounded(distance),
            "success_for_perfect_recovery": rounded(sum(restored_weights)),
            "two_public_pages_disagree": 0}


def calculate():
    finite_upper = 1 - .05 ** (1 / 300)
    return {"original_birth": check_birth(), "sharp_disagreement": sharp_disagreement(),
            "sharp_examples": [sharp_instrument(e) for e in (0, .01, 1/12, 1/3, 2/3)],
            "example_zero_forbidden_300_iid_95_percent_upper":
                {"forbidden_rate": rounded(finite_upper),
                 "Bell_fidelity": sharp_instrument(finite_upper)["Bell_fidelity"],
                 "unlabelled_split_only_fraction": rounded(3 * finite_upper)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2) + "\n").encode()
    destination = HERE / "independent_results.json"
    if args.check:
        if destination.read_bytes() != data:
            raise SystemExit("1999 independent results differ")
    else:
        destination.write_bytes(data)
    print("1999 independent", hashlib.sha256(data).hexdigest()[:12])
