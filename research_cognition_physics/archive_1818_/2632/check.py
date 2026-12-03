"""Check the material exterior channels, remote compensation and two-to-four fusion."""

import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from selection import verify as verify_chiral_content


ROOT = Path(__file__).resolve().parent


def exterior_register(dimension, degree):
    subsets = list(itertools.combinations(range(dimension), degree))
    embedding = np.zeros((dimension ** degree, len(subsets)))
    for col, subset in enumerate(subsets):
        for word in itertools.permutations(subset):
            inversions = sum(left > right for left, right in itertools.combinations(word, 2))
            row = np.ravel_multi_index(word, (dimension,) * degree)
            embedding[row, col] = (-1) ** inversions / math.sqrt(math.factorial(degree))
    assert np.allclose(embedding.T @ embedding, np.eye(len(subsets)))
    return subsets, embedding


def sector_weights(subsets, probabilities, charges):
    weights = [math.prod(probabilities[i] for i in subset) for subset in subsets]
    acceptance = sum(weights)
    by_charge = {}
    for subset, weight in zip(subsets, weights):
        charge = sum(charges[i] for i in subset)
        by_charge[charge] = by_charge.get(charge, Fraction(0)) + weight / acceptance
    return acceptance, {str(k): str(v) for k, v in sorted(by_charge.items())}


def check(spec):
    block_sizes = spec["block_dimensions"]
    dimension = sum(block_sizes)
    probs = [Fraction(p) for count, p in zip(block_sizes, spec["per_address_probabilities"]) for _ in range(count)]
    charges = [charge for count, charge in zip(block_sizes, spec["charge_units"]) for _ in range(count)]
    assert sum(probs) == 1 and sum(charges) == 0
    source = json.loads((ROOT.parent / "2623" / "results.json").read_text(encoding="utf-8"))
    source_yield = Fraction(source["coherent_one_flag_rate_from_six_good_pairs"])
    raw_weights = list(map(Fraction, source["coherent_branch_weights_per_basis_before_normalization"]))
    assert [weight / source_yield for weight in raw_weights] == probs
    assert source["center_charges"] == charges
    matrices, choices, rates, sectors = {}, {}, {}, {}
    for k in spec["arity"]:
        subsets, iso = exterior_register(dimension, k)
        choices[k], matrices[k] = subsets, iso
        rates[k], sectors[k] = sector_weights(subsets, probs, charges)
        word_prob = np.array([float(math.prod(probs[i] for i in word))
                              for word in itertools.product(range(dimension), repeat=k)])
        remote_columns = np.sqrt(word_prob)[:, None] * iso
        # Projecting one actual end leaves its other end in the conjugate code.
        assert np.linalg.norm(remote_columns - iso @ (iso.T @ remote_columns)) < 1e-12
        assert abs(np.linalg.norm(remote_columns) ** 2 - float(rates[k])) < 1e-12
    join = matrices[4].T @ np.kron(matrices[2], matrices[2])
    assert np.allclose(join @ join.T, np.eye(5))
    dim2 = len(choices[2])
    p2 = np.array([float(math.prod(probs[i] for i in z) / rates[2]) for z in choices[2]])
    conditional = np.sum(abs(join) ** 2 * np.kron(p2, p2)[None, :])
    assert abs(conditional - float(rates[4] / rates[2] ** 2)) < 1e-13
    for i, left in enumerate(choices[2]):
        for j, right in enumerate(choices[2]):
            column = join[:, i * dim2 + j]
            assert np.allclose(column, join[:, j * dim2 + i])
            disjoint = set(left).isdisjoint(right)
            assert abs(np.vdot(column, column) - (1 / 6 if disjoint else 0)) < 1e-13
    # A fourth exterior power acts on the missing material index by the dual matrix.
    rng = np.random.default_rng(2632)
    g = np.zeros((5, 5), dtype=complex)
    for sl in (slice(0, 3), slice(3, 5)):
        k = sl.stop - sl.start
        a = rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k))
        g[sl, sl], _ = np.linalg.qr(a)
    g[0, :] *= np.linalg.det(g).conjugate()
    signed_dual = np.zeros((5, 5), dtype=complex)
    for col, subset in enumerate(choices[4]):
        missing = next(i for i in range(5) if i not in subset)
        signed_dual[missing, col] = (-1) ** missing
    minors = np.array([[np.linalg.det(g[np.ix_(rows, cols)]) for cols in choices[4]] for rows in choices[4]])
    assert np.allclose(signed_dual @ minors @ signed_dual.T, g.conj())
    return {
        "local_unilateral_acceptance_from_independent_accepted_W": {str(k): str(v) for k, v in rates.items()},
        "parallel_yield_from_six_k_good_ancestor_pairs": {str(k): str(v * source_yield ** k) for k, v in rates.items()},
        "conditional_charge_probabilities": {str(k): v for k, v in sectors.items()},
        "join_two_accepted_pairs": str(rates[4] / rates[2] ** 2),
        "conditional_disjoint_ordered_plus_minus": ["1/6", "1/3", "0"],
        "compensation_on_other_station": True,
        "linear_dual_verified_on_independent_block_rotation": True,
        "dimensions": {str(k): len(v) for k, v in choices.items()},
        "charged_matter_from_full_exterior_menu": verify_chiral_content(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = check(json.loads((ROOT / "inputs.json").read_text(encoding="utf-8")))
    path = ROOT / "results.json"
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print("PASS", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
