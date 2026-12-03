"""Check the full thermal readout against correlated Fock batches and determinant states."""
import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def spin_response(spin):
    magnetic = np.arange(-spin, spin + 1)
    off_diagonal = np.sqrt((spin - magnetic[:-1]) * (spin + magnetic[:-1] + 1))
    generator = np.diag(off_diagonal, 1) + np.diag(off_diagonal, -1)
    eigenvalues, vectors = np.linalg.eigh(generator)
    output = vectors @ (np.exp(-1j * np.pi * eigenvalues / 4) * vectors[spin])
    return np.sum(np.abs(output[(magnetic + 3) % 3 != 0]) ** 2)


def modes(count, dimension):
    return [t for t in itertools.product(range(count + 1), repeat=dimension) if sum(t) == count]


def pair_effect(dimension, rates):
    packets = modes(3, dimension)
    incoming = list(itertools.product(packets, repeat=2))
    outgoing = {v: i for i, v in enumerate(itertools.product(modes(4, dimension), modes(2, dimension)))}
    transfer = np.zeros((len(outgoing), len(incoming)))
    for col, (left, right) in enumerate(incoming):
        for mode, count in enumerate(right):
            if count:
                new_left, new_right = list(left), list(right)
                new_left[mode] += 1
                new_right[mode] -= 1
                row = outgoing[tuple(new_left), tuple(new_right)]
                transfer[row, col] = math.sqrt((left[mode] + 1) * count)
    eigenvalues, vectors = np.linalg.eigh(transfer.T @ transfer)
    spins = np.rint((np.sqrt(1 + 4 * eigenvalues) - 1) / 2).astype(int)
    np.testing.assert_allclose(eigenvalues, spins * (spins + 1), atol=1e-12)
    return (vectors * rates[spins]) @ vectors.T, len(packets)


def batch_minimum(count, dimension, rates):
    effect, size = pair_effect(dimension, rates)
    first_pair = np.kron(effect, np.eye(size ** (count - 2))).reshape([size] * (2 * count))
    total = np.zeros((size ** count, size ** count))
    for left, right in itertools.combinations(range(count), 2):
        ordering = [left, right] + [r for r in range(count) if r not in (left, right)]
        back = np.argsort(ordering)
        total += first_pair.transpose(tuple(back) + tuple(back + count)).reshape(total.shape)
    return float(np.linalg.eigvalsh(total / math.comb(count, 2))[0])


def determinant_cube(count):
    permutations = list(itertools.permutations(range(count)))
    signs = {p: (-1) ** sum(x > y for x, y in itertools.combinations(p, 2)) for p in permutations}
    coefficients = defaultdict(int)
    for triple in itertools.product(permutations, repeat=3):
        occupations = [0] * count ** 2
        for p in triple:
            for rail, mode in enumerate(p):
                occupations[rail * count + mode] += 1
        coefficients[tuple(occupations)] += math.prod(signs[p] for p in triple)
    # In the polynomial basis X_ij = sum z_i * d/dz_j, so cancellations are exact integers.
    terms = {o: c for o, c in coefficients.items() if c}
    for left, right in itertools.permutations(range(count), 2):
        shifted = defaultdict(int)
        for occ, coefficient in terms.items():
            assert all(sum(occ[r*count:(r+1)*count]) == 3 for r in range(count))
            for mode in range(count):
                old = right * count + mode
                if occ[old]:
                    new = list(occ)
                    new[old] -= 1
                    new[left * count + mode] += 1
                    shifted[tuple(new)] += occ[old] * coefficient
        assert all(c == 0 for c in shifted.values())
    return len(terms)


def run():
    meter = runpy.run_path(str(HERE.parent / "1850/check.py"))
    phase = meter["rail_response"](24, 8)
    low, high = meter["material_readout"]()
    thermal = low + (high - low) * meter["probe_probabilities"](phase)
    np.testing.assert_allclose((thermal + .2) / .525, np.arange(7) % 3 != 0, atol=1e-12)
    rates = np.array([spin_response(s) for s in range(4)])
    np.testing.assert_allclose(rates, [0, 1, .75, .375], atol=1e-12)
    examples = {}
    for count, dimension in [(2, 1), (2, 2), (3, 2), (4, 2)]:
        bound = max(0, 3 * (count - dimension) * (1 + 3/dimension) / (32 * (count - 1)))
        minimum = batch_minimum(count, dimension, rates)
        assert minimum >= bound - 1e-12
        examples[f"N{count}_d{dimension}"] = {"bound": bound, "numerical_minimum": round(max(0, minimum), 10)}
    source = json.loads((HERE.parent / "1849/inputs.json").read_bytes())
    meter_error = json.loads((HERE.parent / "1850/results.json").read_bytes())["single_read_total_error_over_gap"]
    margin = .525 * (examples["N3_d2"]["bound"] - 6 * source["angle_error_radians"]) - 2 * meter_error
    assert margin > 0
    return {"heat_by_k": np.round(thermal, 8).tolist(), "nonmultiple_by_rail_spin": np.round(rates, 8).tolist(),
            "batches": examples, "determinant_nonzero_monomials": {str(n): determinant_cube(n) for n in (2, 3)},
            "N3_d2_conservative_heat_margin_after_both_errors": round(margin, 10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path = HERE / "independent_results.json"
    if args.check:
        assert result == json.loads(path.read_bytes())
        print("1852 independent PASS")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
