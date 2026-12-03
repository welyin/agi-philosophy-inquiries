"""Finite, sparse calculation on three addressed End(V) relations, with native fractions."""
import argparse
import hashlib
import itertools
import json
import math
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path


def sign(perm):
    inversions = sum(x > y for i, x in enumerate(perm) for y in perm[i + 1:])
    return -1 if inversions % 2 else 1


def inner(a, b):
    return sum(value * b.get(key, 0) for key, value in a.items())


def outer_basis(a, b):
    """Integer tensors. Basis bra at the unmeasured end is its conjugate."""
    three, two = [], []
    for missing in a:
        vector = {}
        for i, j in itertools.permutations(set(a) - {missing}):
            for u, v in itertools.permutations(b):
                for neutral in a:
                    key = ((u, i), (v, j), (neutral, neutral))
                    vector[key] = sign((missing, i, j)) * sign((u, v))
        three.append(vector)
    # The last dual doublet is in the ordinary dual basis; a fixed epsilon basis
    # identifies it with B times inverse det(B).
    for w in b:
        vector = {}
        for i, j, k in itertools.permutations(a):
            for u, v in itertools.permutations(b):
                vector[((i, u), (j, v), (k, w))] = sign((i, j, k)) * sign((u, v))
        two.append(vector)
    return three, two


def whole_antisymmetrized(vector, count):
    result = defaultdict(int)
    for key, value in vector.items():
        for order in itertools.permutations(range(count)):
            permuted = tuple(key[i] for i in order) + key[count:]
            result[permuted] += sign(order) * value
    return {key: value for key, value in result.items() if value}


def determinant_test(vectors, colors):
    """A diagonal torus tests the weights, including all three color phases."""
    angles = [2, 5, 11, 17, 29]  # integers, before taking phases modulo 2pi
    da, db = sum(angles[i] for i in colors), sum(angles[i] for i in (3, 4))
    expected = [angles[i] - da + db for i in colors]
    # A basis of B* det(B)^-1 is B det(B)^-2 in reversed epsilon order.
    expected.extend([-angles[w] + da - db for w in (3, 4)])
    for vec, exponent in zip(vectors, expected):
        got = {sum(angles[i] - angles[j] for i, j in key) for key in vec}
        assert got == {exponent}
    return expected


def calculate(spec, folder):
    a, b = spec["index_sets"]["A"], spec["index_sets"]["B"]
    p = list(map(F, spec["single_schmidt_probabilities"]))
    parent = json.loads((folder / spec["single_parent_lcu_l1_source"]).read_text(encoding="utf-8"))
    eta = F(spec["single_parent_ideal_success"])
    assert eta == F(parent["end_to_end_ideal_rate"])
    assert [p[a[0]], p[b[0]]] == [F(q) for q, dim in parent["schmidt_weights_and_multiplicities"]]
    three, two = outer_basis(a, b)
    basis = three + two
    gram = [[inner(v, w) for w in basis] for v in basis]
    assert gram == [[12 * int(i == j) for j in range(5)] for i in range(5)]
    for v in three:
        assert not whole_antisymmetrized(v, 2)
    for v in two:
        assert not whole_antisymmetrized(v, 3)
    raw = []
    for v in basis:
        entries = {math.prod(p[i] * p[j] for i, j in key) for key in v}
        assert len(entries) == 1
        raw.append(entries.pop())
    success = sum(raw)
    normalized = [q / success for q in raw]
    assert normalized == p and success == F(2, 16807)
    cross = sum(p[i] * p[j] for i in a for j in b)
    separate = [cross ** 2 * F(3, 6 ** 2), cross ** 3 * F(2, 6 ** 3)]
    assert separate == [F(3, 2401), F(2, 117649)]
    check_weights = determinant_test(basis, a)
    charges = []
    for vec in basis:
        possible = {sum(int(i in a) - int(j in a) for i, j in key) for key in vec}
        assert len(possible) == 1
        charges.append(possible.pop())
    assert charges == [-2, -2, -2, 3, 3]
    sector_a, sector_b = sum(normalized[:3]), sum(normalized[3:])
    blocked = sector_a ** 2 + sector_b ** 2
    fringes = []
    for t in map(F, spec["readout_phase_in_turns"]):
        phase = 2 * math.pi * float(t)
        fringes.append({"phase_turns":str(t),
                        "new_rejoin":round(float(blocked) + 2 * float(sector_a * sector_b) * math.cos(5 * phase), 12),
                        "old_one_end_rejoin":round(float(blocked) + 2 * float(sector_a * sector_b) * math.cos(phase), 12)})
    l1 = F(parent["projector_lcu_l1"])
    return {"basis_norm_squared": [row[i] for i, row in enumerate(gram)],
            "diagonal_test_integer_exponents":check_weights, "center_charges":charges,
            "whole_relation_antisymmetrizer_acceptance_on_each_codeword":[0]*5,
            "cross_orientation_fraction":str(cross), "separate_task_rates_from_prepared_pairs":list(map(str,separate)),
            "coherent_branch_weights_per_basis_before_normalization":list(map(str,raw)),
            "coherent_one_flag_rate_from_six_good_pairs":str(success),
            "coherent_rate_from_six_parallel_ideal_parent_launches":str(success * eta ** 6),
            "coherent_rate_from_six_parallel_permutation_parent_launches":str(success * (eta / l1 ** 2) ** 6),
            "normalized_schmidt_spectrum":list(map(str,normalized)), "branch_public_rejoin":str(blocked),
            "rejoin_fringe":fringes,
            "new_relation_only_center_kernel_orders":[5 ** n for n in spec["kernel_depths"]],
            "units":"Each rate uses the denominator in its name; no actual experimental counts."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    result = calculate(json.loads((here/"inputs.json").read_text(encoding="utf-8")), here)
    data = (json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    if args.check:
        assert json.loads((here/"results.json").read_bytes()) == result
    else:
        (here/"results.json").write_bytes(data)
    print("PASS", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
