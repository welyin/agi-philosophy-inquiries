"""Exact finite-field rank witness for physical exchange on six spin-1/2 particles."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

PRIME = 101


def echelon(matrix):
    work = matrix.copy() % PRIME
    pivots = []
    for col in range(work.shape[1]):
        row = len(pivots)
        choices = np.flatnonzero(work[row:, col])
        if not len(choices):
            continue
        other = row + choices[0]
        work[[row, other]] = work[[other, row]]
        work[row] = work[row] * pow(int(work[row, col]), -1, PRIME) % PRIME
        factors = work[:, col].copy()
        factors[row] = 0
        work = (work - factors[:, None]*work[row]) % PRIME
        pivots.append(col)
        if len(pivots) == work.shape[0]:
            break
    return work, pivots


def add_direction(matrix, basis):
    row = matrix.flatten() % PRIME
    for pivot, previous in sorted(basis.items()):
        row = (row - row[pivot]*previous) % PRIME
    support = np.flatnonzero(row)
    if not len(support):
        return False
    pivot = int(support[0])
    basis[pivot] = row * pow(int(row[pivot]), -1, PRIME) % PRIME
    return True


def exchange_rank():
    configurations = list(itertools.combinations(range(6), 2))
    raising = np.array([[int(site in pair) for pair in configurations] for site in range(6)])
    reduced, pivots = echelon(raising)
    free = [j for j in range(15) if j not in pivots]
    kernel = np.zeros((15, len(free)), dtype=int)
    kernel[free] = np.eye(len(free), dtype=int)
    kernel[pivots] = -reduced[:, free] % PRIME
    assert len(pivots) == 6 and len(free) == 9 and not (raising @ kernel % PRIME).any()

    generators = []
    for site in range(5):
        swap = list(range(6))
        swap[site], swap[site+1] = swap[site+1], swap[site]
        permuted = [configurations.index(tuple(sorted((swap[i], swap[j]))))
                    for i, j in configurations]
        action = kernel[permuted][free]
        assert np.array_equal(kernel[permuted], kernel @ action % PRIME)
        identity = np.eye(len(free), dtype=int)
        generators.append((len(free)*action - np.trace(action)*identity) % PRIME)

    basis = {}
    queue = []
    for gen in generators:
        if add_direction(gen, basis):
            queue.append(gen)
    breadth_counts = [len(queue)]
    while queue:
        following = []
        for element in queue:
            for gen in generators:
                bracket = (element @ gen - gen @ element) % PRIME
                if add_direction(bracket, basis):
                    following.append(bracket)
        if following:
            breadth_counts.append(len(following))
        queue = following
    assert len(basis) == 80
    return breadth_counts, pivots, free


def evaluate():
    def multiplicity(n, down):
        return math.comb(n, down) - (math.comb(n, down-1) if down else 0)
    capacities = [max(multiplicity(n, d) for d in range(n//2+1)) for n in range(1, 7)]
    assert capacities == [1, 1, 2, 3, 5, 9]
    assert multiplicity(6, 2) == 9 and multiplicity(6, 3) == 5
    # For two spectator spins in distinct independent singlets the reduced state is I_4/4.
    swap_two = np.eye(4, dtype=int)[[0, 2, 1, 3]]
    twice_projector = np.eye(4, dtype=int) + swap_two
    assert np.array_equal(twice_projector @ twice_projector, 2*twice_projector)
    triplet_probability = np.trace(twice_projector)/8
    breadth, pivots, free = exchange_rank()
    return {"round": 2501, "max_space_rotation_multiplicity_by_receiver_size_1_to_6": capacities,
            "six_spin_J1_multiplicity": 9, "six_spin_J0_multiplicity": 5,
            "unconditioned_triplet_fraction_given_four_singlets_distinct_pair_cut": float(triplet_probability),
            "prime_for_exact_rank_witness": PRIME, "raising_pivot_columns": pivots,
            "free_columns": free, "new_directions_at_each_bracket_depth": breadth,
            "rank_mod_prime_of_complexified_traceless_exchange_Lie_algebra": sum(breadth),
            "unused_internal_dimensions_available_as_reference": 9-6}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    verify = parser.parse_args().check
    payload = (json.dumps(evaluate(), indent=2)+"\n").encode()
    dest = Path(__file__).with_name("independent_results.json")
    if verify:
        assert dest.read_bytes() == payload
    else:
        dest.write_bytes(payload)
    print("2501 independent", hashlib.sha256(payload).hexdigest()[:12])
