"""Two-basis tests of a three-flavor weak vertex, including finite references."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


DIM = 3
ID = np.eye(DIM, dtype=complex)
FOURIER = np.exp(2j * np.pi * np.outer(np.arange(DIM), np.arange(DIM)) / DIM) / np.sqrt(DIM)
CHARGES = ((0, 0), (1, 0), (0, 1))


def test_matrices(target):
    """Normalized, input-conjugate Choi convention. Position order is input,out."""
    tests = []
    for basis in (ID, FOURIER):
        vectors = [np.kron(column.conj(), target @ column) for column in basis.T]
        tests.append(sum(np.outer(v, v.conj()) for v in vectors))
    ideal = sum(np.kron(column.conj(), target @ column) for column in ID.T) / np.sqrt(DIM)
    top = np.outer(ideal, ideal.conj())
    assert np.allclose(tests[0] @ tests[1], top)
    assert min(np.linalg.eigvalsh(np.eye(9) + top - sum(tests))) > -1e-12
    return tests, top


def choi(kraus):
    vectors = [op.T.reshape(-1) for op in kraus]
    result = sum(np.outer(v, v.conj()) for v in vectors)
    return result / np.trace(result).real


def score(kraus, target=ID):
    channel = choi(kraus)
    tests, top = test_matrices(target)
    return [float(np.trace(channel @ proj).real) for proj in (*tests, top)]


def random_unitary(rng):
    v = rng.normal(size=(DIM, DIM)) + 1j * rng.normal(size=(DIM, DIM))
    return np.linalg.qr(v)[0]


def reservoir_gram(width):
    """Calculate overlaps using actual finite source and receiver charge addresses."""
    base = [(p, q) for p in range(1, width+1) for q in range(1, width+1)]
    states = []
    for dp, dq in CHARGES:
        states.append({(p-dp, q-dq) for p, q in base})
    return np.array([[len(x & y) / width**2 for y in states] for x in states])


def finite_reference_test(width):
    gram = reservoir_gram(width)
    assert np.allclose(np.diag(gram), 1)
    # A separate synchronized receiver makes the second assignment overlap.
    factor = gram * gram
    for basis in (ID, FOURIER):
        for column in basis.T:
            state = np.outer(column, column.conj())
            prepared = state * gram
            output_counts = [np.trace(prepared @
                             (np.outer(v, v.conj()) * gram)).real for v in basis.T]
            assert np.isclose(sum(output_counts), 1)
    score_x = float(np.sum(factor) / 9)
    s = Fraction(width-1, width)
    exact = (3 + 4*s*s + 2*s**4) / 9
    assert math.isclose(score_x, float(exact))
    return {"N": width, "two_basis_sum": round(1+float(exact), 10),
            "F_X": str(exact), "equal_weight_excludes": exact > Fraction(5, 9),
            "rank_two_excludes": exact > Fraction(2, 3)}


def compute():
    rank1 = np.diag([1, 0, 0])
    rank2 = ID-rank1
    fz, fx, ent = score([rank1, rank2])
    assert np.allclose([fz, fx, ent], [1, 5/9, 5/9])
    robust = score([rank2])
    assert np.allclose(robust, [1, 2/3, 2/3])
    plus = (rank1+rank2) / np.sqrt(2)
    minus = (rank1-rank2) / np.sqrt(2)
    assert np.allclose(plus.conj().T @ plus, ID/2)
    assert np.allclose(score([plus]), [1, 1, 1])
    assert np.allclose(choi([plus, minus]), choi([rank1, rank2]))
    rng = np.random.default_rng(2565)
    for _ in range(28):
        target = random_unitary(rng)
        left = random_unitary(rng) @ rank1 @ random_unitary(rng)
        right = random_unitary(rng) @ rank2 @ random_unitary(rng)
        z, x, e = score([left, right], target)
        assert z+x <= 1+e+1e-12 and e <= 5/9+1e-12
        z, x, e = score([0.02*left, 0.98*right], target)
        assert z+x <= 1+e+1e-12 and e <= 2/3+1e-12
    reference = [finite_reference_test(n) for n in range(1, 9)]
    assert next(r["N"] for r in reference if r["equal_weight_excludes"]) == 3
    assert next(r["N"] for r in reference if r["rank_two_excludes"]) == 5
    launches = 1000000
    delta = math.sqrt(math.log(4/0.01)/(2*launches))
    demo = [500000, 354400]
    bound = sum(max(0, n/launches-delta)/(0.5+delta) for n in demo)
    assert bound > 5/3
    return {
        "saturated_equal_incoherent_split": {"F_Z": 1, "F_X": "5/9", "sum": "14/9"},
        "saturated_rank_at_most_two": {"F_Z": 1, "F_X": "2/3", "sum": "5/3"},
        "coherently_accepted_plus_only": {"success_each_flavor": "1/2", "two_basis_sum": 2},
        "finite_independent_energy_references": reference,
        "synthetic_two_independent_batches": {
            "attempts_per_basis": launches, "accepted_per_basis": 500000,
            "correct_Z_X": demo, "family_failure": 0.01,
            "one_sided_deviation": round(delta, 10),
            "lower_bound_on_sum": round(bound, 10),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(compute(), sort_keys=True, indent=2) + "\n").encode()
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        if target.read_bytes() != raw:
            raise SystemExit("2565 independent result mismatch")
    else:
        target.write_bytes(raw)
    print("2565 independent", hashlib.sha256(raw).hexdigest()[:12])
