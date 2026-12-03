"""Exact entanglement delivery across seven energy-matched, phase-labeled slots."""
import argparse
import hashlib
import json
import math
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SLOTS = tuple(range(1, 8))


def parity(word):
    return word.bit_count() % 2


def syndrome(source_addresses, word):
    value = 0
    for index, address in enumerate(source_addresses):
        if word & (1 << index):
            value ^= address
    return value


def protected_dimension(addresses):
    labels = [syndrome(addresses, word) for word in range(1 << len(addresses))]
    populations = Counter(labels)
    multiplicity = populations[0]
    assert all(count == multiplicity for count in populations.values())
    assert multiplicity == 1 << (multiplicity.bit_length() - 1)
    return multiplicity.bit_length() - 1


def erasure_statistics(availability):
    law = Counter()
    for count in range(8):
        probability = availability ** count * (1 - availability) ** (7 - count)
        for addresses in combinations(SLOTS, count):
            law[protected_dimension(addresses)] += probability
    assert sum(law.values()) == 1
    return {
        "probability_of_at_least_one_exact_gate": float(1-law[0]),
        "mean_exact_gates_per_seven_slots": float(sum(k * p for k, p in law.items())),
        "gate_count_probabilities": {str(k): float(p) for k, p in sorted(law.items())},
    }


def calculate():
    source = json.loads((HERE.parent / "1987/results.json").read_bytes())
    paid_yield = Fraction(source["held_pair"]["physical_herald_rate"])
    assert paid_yield == Fraction(27, 128)
    # All one- and two-slot process marginals are completely dephasing in both devices.
    for left, right in combinations(SLOTS, 2):
        pair = Counter((parity(u & left), parity(u & right)) for u in range(8))
        assert set(pair.values()) == {2} and len(pair) == 4

    # Average over physically prepared page values; this 128x128 matrix
    # represents the full density matrix on its maximally correlated support.
    words = range(128)
    labels = [syndrome(SLOTS, word) for word in words]
    signs = np.array([[(-1) ** parity(u & label) for label in labels] for u in range(8)])
    rho = signs.T @ signs / (8 * 128)
    ordered = sorted(words, key=lambda x: (labels[x], x))
    expected = np.kron(np.eye(8) / 8, np.ones((16, 16)) / 16)
    np.testing.assert_allclose(rho[np.ix_(ordered, ordered)], expected)
    independent = np.eye(128) / 128
    assert np.allclose(rho.diagonal(), independent.diagonal())
    # For maximally correlated states ||rho^TB||_1 is the sum of the absolute coefficients.
    logneg = math.log2(np.sum(abs(rho)))
    assert abs(logneg - 4) < 1e-13
    triple_parities = [(-1)**sum(parity(u & a) for a in (1,2,3)) for u in range(8)]
    assert triple_parities == [1] * 8
    # Seven three-element lines have one dependency; all other triples are independent.
    geometry = Counter((len(subset), protected_dimension(subset))
                       for n in range(8) for subset in combinations(SLOTS, n))
    assert geometry[(3,1)] == 7 and geometry[(3,0)] == 28
    return {
        "ready_pair_per_original_two_pass_batch": float(paid_yield),
        "ready_four_gate_output_given_all_seven": logneg,
        "uniform_independent_phase_page_exact_gates": 0,
        "separate_two_local_X_returns_three_slot_product_averages": [1,0],
        "three_slot_matching_subset_examples": {str(s): protected_dimension(s)
                                                for s in [(1,2,3),(1,2,4)]},
        "at_fixed_seven_launched_pairs_and_three_quarters_independent_arrival":
            erasure_statistics(Fraction(3,4)),
        "at_seven_raw_two_pass_batches_and_three_quarters_independent_arrival":
            erasure_statistics(paid_yield * Fraction(3,4)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    data = (json.dumps(calculate(), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    target = HERE / "independent_results.json"
    if check:
        if data != target.read_bytes():
            raise ValueError("seven-slot cut result changed")
    else:
        target.write_bytes(data)
    print("1990 independent", hashlib.sha256(data).hexdigest()[:12])
