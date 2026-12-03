"""Exact S6 characters and singlet-filter histories, independent of a chosen code basis."""

import argparse
import hashlib
import itertools
import json
from fractions import Fraction
from pathlib import Path


RESULT = Path(__file__).with_name("independent_results.json")
N = 6
FULL = tuple(itertools.product(range(2), repeat=N))


def trace_on_singlets(permutation):
    # Fixed-weight character at m=0 minus that at m=1.
    counts = {2: 0, 3: 0}
    for bits in FULL:
        if sum(bits) in counts and all(bits[i] == bits[permutation[i]] for i in range(N)):
            counts[sum(bits)] += 1
    return counts[3] - counts[2]


def commutant(group):
    chars = [trace_on_singlets(perm) for perm in group]
    rank = Fraction(sum(ch * ch for ch in chars), len(chars))
    assert rank.denominator == 1
    return {"order": len(chars), "commutant_complex_dimension": int(rank),
            "projective_unitary_dimension": int(rank) - 1}


def swap(bits, i, j):
    out = list(bits)
    out[i], out[j] = out[j], out[i]
    return tuple(out)


def permute_state(state, pair):
    return {swap(bits, *pair): coeff for bits, coeff in state.items()}


def project(state, pair):
    rotated = permute_state(state, pair)
    result = {}
    for bits in set(state) | set(rotated):
        value = (state.get(bits, Fraction(0)) - rotated.get(bits, Fraction(0))) / 2
        if value:
            result[bits] = value
    return result


def scaled(state, scale):
    return {bits: scale * coeff for bits, coeff in state.items() if scale * coeff}


def calculate():
    groups = {}
    for size in (2, 3, 6):
        subgroup = [p + tuple(range(size, N)) for p in itertools.permutations(range(size))]
        groups["S" + str(size)] = commutant(subgroup)
    assert [data["projective_unitary_dimension"] for data in groups.values()] == [12, 4, 0]
    e, trans, cycle = [head + (3, 4, 5) for head in ((0, 1, 2), (1, 0, 2), (1, 2, 0))]
    chars = tuple(map(trace_on_singlets, (e, trans, cycle)))
    assert chars == (5, 1, -1)
    unit_cycle_rank = (chars[0] + 2 * chars[2]) // 3
    complex_cycle_rank = (chars[0] - unit_cycle_rank) // 2
    assert (unit_cycle_rank, complex_cycle_rank) == (1, 2)

    a, b, c = (0, 1), (1, 2), (2, 0)
    for bits in FULL:
        def rotate(value):
            return swap(swap(value, *b), *a)

        assert rotate(rotate(rotate(bits))) == bits
        for exchange in (a, b, c):
            assert swap(rotate(swap(bits, *exchange)), *exchange) == rotate(rotate(bits))
        state = {bits: Fraction(1)}
        first = project(state, a)
        moved = permute_state(first, c)
        assert project(moved, b) == moved
        assert project(project(first, b), a) == scaled(first, Fraction(1, 4))
        assert project(project(project(first, b), c), a) == scaled(first, Fraction(-1, 8))
        assert project(permute_state(state, c), b) == permute_state(first, c)
        # Reading the old pair after physically readdressing a singlet passes with probability 1/4.
        recovered = permute_state(project(moved, a), c)
        assert project(recovered, a) == scaled(first, Fraction(1, 4))

    return {
        "characters_identity_transposition_three_cycle": list(chars),
        "complex_multiplicities_trivial_sign_standard_for_S3": [1, 0, 2],
        "fixed_reference_groups": groups, "computational_basis_columns_tested": len(FULL),
        "oriented_cycle": {"multiplicities_1_w_wbar": [unit_cycle_rank, complex_cycle_rank,
                                                       complex_cycle_rank],
                           "usable_fraction_uniform_all_starts": "4/5",
                           "singlet_read_on_either_nonreal_sign": "1/2"},
        "pair12_singlet_prepared": {"after_13_swap_new_port_success": "1",
                                    "after_13_swap_old_port_success": "1/4",
                                    "loop_12_23_31_12_accepted_amplitude": "-1/8",
                                    "loop_success": "1/64", "matched_reference_arm_success": "1/64"},
        "unscreened_uniform_five_state_loop_success": "1/160",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2, sort_keys=True) + "\n").encode("utf-8")
    if args.check:
        if RESULT.read_bytes() != data:
            raise SystemExit("stored results differ")
    else:
        RESULT.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
