"""Six-body invariant conversions and finite positive-temperature preparation tests."""

import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path


FILE = Path(__file__).with_name("independent_results.json")


def pairings(items):
    if not items:
        yield ()
        return
    first, rest = items[0], items[1:]
    for index, partner in enumerate(rest):
        for tail in pairings(rest[:index] + rest[index + 1:]):
            yield ((first, partner),) + tail


def epsilon(indices):
    if len(set(indices)) != len(indices):
        return 0
    inversions = sum(a > b for j, a in enumerate(indices) for b in indices[j + 1:])
    return (-1) ** inversions


def invariant_gram(dimension):
    sites = tuple(range(6))
    if dimension == 2:
        partitions = list(pairings(sites))
    else:
        partitions = [(part, tuple(i for i in sites if i not in part))
                      for part in itertools.combinations(sites, 3) if 0 in part]
    words = list(itertools.product(range(dimension), repeat=6))
    vectors = [[math.prod(epsilon(tuple(word[i] for i in block)) for block in partition)
                for word in words] for partition in partitions]
    gram = [[sum(a*b for a, b in zip(first, second)) for second in vectors] for first in vectors]
    return gram


def exact_rank(matrix):
    work = [[Fraction(x) for x in row] for row in matrix]
    rank = 0
    for column in range(len(work[0])):
        pivot = next((i for i in range(rank, len(work)) if work[i][column]), None)
        if pivot is None:
            continue
        work[rank], work[pivot] = work[pivot], work[rank]
        for i in range(rank + 1, len(work)):
            multiple = work[i][column] / work[rank][column]
            work[i] = [a - multiple*b for a, b in zip(work[i], work[rank])]
        rank += 1
    return rank


def hook_dimension(shape):
    cells = [(row, col) for row, width in enumerate(shape) for col in range(width)]
    product = math.prod(shape[row] - col + sum(width > col for width in shape[row + 1:])
                        for row, col in cells)
    return math.factorial(len(cells)) // product


def thermal(ratio):
    t = 1 / (3 + 2 * ratio)
    s = ratio * t
    g_low = 1 / (2 + 3 * ratio**5)
    g_high = ratio**5 * g_low
    success = g_high / t
    assert success < g_low / s
    assert 3 * g_high + 2 * g_low * ratio**6 == success
    assert g_high == success*t and ratio**6 * g_low == success*s
    return t, s, g_high, g_low, success


def calculate():
    singlets = {}
    for dim, shape in ((2, (3, 3)), (3, (2, 2, 2))):
        gram = invariant_gram(dim)
        rank = exact_rank(gram)
        assert rank == hook_dimension(shape) == 5
        singlets[str(dim)] = {"full_shell_dimension": dim**6, "explicit_tensors": len(gram),
                              "gram_rank": rank, "hook_multiplicity": hook_dimension(shape)}
    for z in (Fraction(1, 4), Fraction(1, 2), Fraction(4, 5)):
        thermal(z)

    # Count the only shell allowing hot/old energy transfer, retaining actual dimensionful charges.
    branches = []
    for child_high in (False, True):
        for num_old_high in range(6):
            energy = 5 * int(child_high) + num_old_high
            if energy != 5:
                continue
            full_charge = (10 if child_high else -15) - 2 * (5 - num_old_high) + 3 * num_old_high
            assert full_charge == 0
            dimension = (3 if child_high else 2) * math.comb(5, num_old_high)
            dimension *= 3**(5 - num_old_high) * 2**num_old_high
            branches.append({"child_high": child_high, "old_high_count": num_old_high,
                             "full_charge": full_charge, "dimension": dimension})

    z = Fraction(1, 4)  # Actual round-2622 per-microstate ratio.
    t, s, g_high, g_low, success = thermal(z)
    positive = 5 * t**6
    negative = 5 * s**6
    assert positive / negative == 1/z**6
    assert (positive - negative) * 5 == Fraction(14625, 1075648)
    assert success == Fraction(7, 4102)
    # On this spectrum E=(q+15)*Delta/5; same beta and mu=6Delta/25 as an alternative.
    beta_delta = -math.log(z)
    ratio_chemical = math.exp(-beta_delta * (5 - 25 * 6/25))
    assert math.isclose(ratio_chemical, float(t/s))
    rel_entropy = 3*float(t)*math.log(t/g_high) + 2*float(s)*math.log(s/g_low)
    return {
        "extreme_shells": branches, "invariant_contractions": singlets, "relative_beta": "-1/5",
        "beta_Delta_ln4": {"per_address_high_child_A": str(t), "per_address_low_child_B": str(s),
                           "heat_prob_plus_5_Delta": str(positive), "heat_prob_minus_5_Delta": str(negative),
                           "no_transfer_probability": str(1-positive-negative),
                           "mean_incoming_old_energy_over_Delta": str((positive-negative)*5),
                           "child_and_partner_trace_distance_lower_bound": str(positive-negative),
                           "directional_odds": str(positive/negative), "positive_supply_success": str(success),
                           "positive_supply_low_count_acceptance": str(z**6),
                           "positive_temperature_free_energy_lower_bound_over_Delta": round(rel_entropy/beta_delta, 9),
                           "neutral_gap_high_low_ratio_at_inverted_beta": round(float(z)**(-1/5), 9),
                           "neutral_gap_high_low_ratio_at_positive_beta": float(z)},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2, sort_keys=True) + "\n").encode("utf-8")
    if args.check:
        if FILE.read_bytes() != data:
            raise SystemExit("stored results differ")
    else:
        FILE.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
