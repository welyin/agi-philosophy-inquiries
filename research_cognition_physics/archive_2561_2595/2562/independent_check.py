"""Test exact energy-resolved capacity for pure blanks with an entangled catalyst."""
import argparse
import hashlib
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def sector_limit(cells, ground_prob, capacities):
    return sum(min(math.comb(cells, k), capacity)
               * ground_prob**(cells - k) * (1 - ground_prob)**k
               for k, capacity in enumerate(capacities))


def finite_ladder(cells):
    """Explicit conserving swap for one raw word in every excitation shell."""
    words = 2**cells
    levels = cells + 1
    swaps = np.arange(words * levels)
    for energy in range(1, levels):
        representative = 2**energy - 1
        src = representative * levels
        dst = energy
        swaps[src], swaps[dst] = dst, src
    assert len(np.unique(swaps)) == len(swaps)
    h = np.array([s.bit_count() + e for s in range(words) for e in range(levels)])
    assert np.array_equal(h, h[swaps])
    return int(np.count_nonzero(swaps[::levels] < levels)) / words


def borrowed_memory_test():
    """A charge-preserving joint unitary need not act trivially on the old memory."""
    rng = np.random.default_rng(2562)
    memory, words, levels = 2, 4, 3
    charges = np.array([m + s.bit_count() + w for m in range(memory)
                        for s in range(words) for w in range(levels)])
    full = len(charges)
    unitary = np.zeros((full, full), dtype=complex)
    for charge in np.unique(charges):
        group = np.flatnonzero(charges == charge)
        count = len(group)
        block = rng.normal(size=(count, count)) + 1j * rng.normal(size=(count, count))
        orthogonal, _ = np.linalg.qr(block)
        unitary[np.ix_(group, group)] = orthogonal
    assert np.allclose(unitary.conj().T @ unitary, np.eye(full))
    # Bell-state projection on old memory and its original partner.
    kraus = np.trace(unitary.reshape(memory, words * levels, memory, words * levels),
                     axis1=0, axis2=2) / memory
    assert np.linalg.norm(kraus, ord=2) <= 1 + 1e-12
    success = float(np.sum(np.abs(kraus[:levels, ::levels])**2) / words)
    assert 0 < success < sector_limit(2, 0.5, [1, 1, 1])
    return success


def six_store_capacity():
    prior = json.loads((HERE.parent / "../archive_2486_2525/2516/inputs.json").read_text(encoding="utf-8"))
    addresses = prior["longitudinal_coordinates_in_a"] * 2
    words = list(product(prior["levels"], repeat=len(addresses)))

    def charges(word):
        return sum(word), sum(a * n for a, n in zip(addresses, word))

    target = (1,) * len(addresses)
    counts = Counter(map(charges, words))
    target_pair = charges(target)
    representatives = {}
    for word in words:
        representatives.setdefault(charges(word), word)
    # In every distinct charge pair pick an input, and swap it with the pure
    # target plus the corresponding independently accessible dump state.
    representatives[target_pair] = target
    for pair, word in representatives.items():
        shift = tuple(q - t for q, t in zip(pair, target_pair))
        assert charges(word) == tuple(t + s for t, s in zip(target_pair, shift))
    assert len(words) == sum(counts.values()) == 729
    assert len(representatives) == 77 and counts[target_pair] == 35
    energy_only = sum(pair[1] == target_pair[1] for pair in counts)
    assert energy_only == 7
    return {"old_coordinates": addresses, "target_charges": list(target_pair),
            "original_joint_shell_multiplicity": counts[target_pair],
            "word_count": len(words), "one_dump_state_per_joint_charge": len(counts),
            "one_dump_state_per_energy_at_fixed_moment": energy_only,
            "all_raw_microstates_in_waste": sum(counts.values())}


def compute():
    count = 8
    capacities = [1] * (count + 1)
    same_energy_capacity = sector_limit(count, 0.5, capacities)
    attained = finite_ladder(count)
    assert attained == same_energy_capacity == 9/256
    equal_dimension = sector_limit(count, 0.5, [count + 1] + [0] * count)
    enough_waste = sector_limit(count, 0.5, [math.comb(count, k) for k in range(count + 1)])
    assert equal_dimension == 1/256 and enough_waste == 1
    # Equal one-cell spectra and equal mean energy, with correlations recorded separately.
    identical_marginals_iid = sector_limit(count, 0.7, capacities)
    all_identical_stream = 1.0  # Only the two extreme energy sectors are occupied.
    return {"same_six_stores_as_2516": six_store_capacity(), "cells": count, "nondegenerate_energy_ladder_limit_and_achieved": attained,
            "same_dimension_zero_energy_waste_limit": equal_dimension,
            "fully_degenerate_per_shell_limit": enough_waste,
            "one_cell_ground_probability": 0.7,
            "iid_stream_ladder_limit": round(identical_marginals_iid, 9),
            "perfectly_correlated_stream_ladder_limit": all_identical_stream,
            "returned_entangled_memory_random_unitary_example": round(borrowed_memory_test(), 8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(compute(), indent=2) + "\n").encode()
    target = HERE / "independent_results.json"
    if args.check:
        assert target.read_bytes() == data
        print("2562 independent", hashlib.sha256(data).hexdigest()[:12])
    else:
        target.write_bytes(data)
