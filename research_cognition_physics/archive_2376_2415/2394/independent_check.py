"""无后选制备、简并余料及六光子实验的可复算界。--check 验原字节。"""
import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
import hashlib
import json
from math import ceil, comb, gcd, log2, sqrt
from pathlib import Path

import numpy as np


def represented(value):
    return {"exact": str(value), "decimal": round(float(value), 12)}


def calculate():
    dimension = comb(9, 3)
    hot_pairs = list(combinations(range(5), 2))
    target = [(pair, cold) for pair in hot_pairs for cold in range(4)]
    allowed = len(target)
    common = gcd(allowed, dimension)
    exact_seed, final_labels = allowed // common, dimension // common
    # Deterministic reversible classical extension on all accepted input labels.
    output_pairs = [divmod(i, final_labels) for i in range(dimension * exact_seed)]
    assert len(set(output_pairs)) == allowed * final_labels
    assert set(Counter(k for k, _ in output_pairs).values()) == {final_labels}
    # Five equally likely seed values exactly match ALL one-site thermometers.
    weighted = {word: 10 + ((word[0][1] - word[0][0]) in (1, 4)) for word in target}
    total = sum(weighted.values())
    hot_marginal = [F(sum(count for (pair, _), count in weighted.items() if s in pair), total) for s in range(5)]
    cold_marginal = [F(sum(count for (_, cold), count in weighted.items() if s == cold), total) for s in range(4)]
    assert hot_marginal == [F(2, 5)] * 5 and cold_marginal == [F(1, 4)] * 4
    adjacent = F(sum(count for (pair, _), count in weighted.items() if pair[1] - pair[0] in (1, 4)), total)
    assert total == dimension * 5
    min_tag = ceil(F(dimension, allowed))
    # Exact formula for the complement, with an independent numeric Gram/projector test.
    excluded = np.zeros((30, 9))
    for j in range(9):
        excluded[j * 3, j] = sqrt((9 - j) / 10)
        excluded[(j + 1) * 3 + 1, j] = sqrt((j + 1) / 10)
    projector = np.eye(30) - excluded @ excluded.T
    assert np.max(np.abs(projector @ projector - projector)) < 1e-14
    assert np.max(np.abs(excluded.T @ excluded - np.eye(9))) < 1e-14
    blocks = projector.reshape(10, 3, 10, 3)
    assert np.max(np.abs(np.trace(blocks, axis1=1, axis2=3) - 2.1 * np.eye(10))) < 1e-14
    assert round(np.trace(projector)) == 21
    tag = [F(11, 42), F(11, 42), F(10, 21)]
    assert np.max(np.abs(np.trace(blocks, axis1=0, axis2=2) / 21 - np.diag([float(t) for t in tag]))) < 1e-14
    tag_entropy = -sum(float(t) * log2(float(t)) for t in tag)
    # Real pure state in one fixed energy shell. Householder identity verifies reachability.
    shell_words = list(combinations(range(9), 3))
    pure = np.ones(dimension) / sqrt(dimension)
    split = np.array([sum(i < 5 for i in word) == 2 for word in shell_words], dtype=float) / sqrt(allowed)
    direction = pure - split
    reflected = pure - 2 * np.dot(direction, pure) / np.dot(direction, direction) * direction
    assert np.max(np.abs(reflected - split)) < 1e-14
    p_diag = F(1, comb(6, 3))
    reported, error = F(654, 1000), F(24, 1000)
    return {
        "uniform_original_shell_rank": dimension,
        "target_shell_rank": allowed,
        "single_projection_yield": represented(F(allowed, dimension)),
        "smallest_pure_flag_dimension_with_coherent_shell_control": min_tag,
        "classical_no_seed_best_total_variation_given_sector_support": represented(F(3, 70)),
        "uniform_seed_for_uniform_independent_output": exact_seed,
        "equiprobable_final_labels": final_labels,
        "increase_in_register_entropy_bits_for_independent_protocol": round(log2(final_labels / exact_seed), 12),
        "five_way_seed_single_site_match_pair_holdout": {"warm_pair_label_adjacent": represented(adjacent),
                                                         "uniform_sector": "1/2"},
        "coherent_flag_probabilities": [str(t) for t in tag],
        "coherent_flag_material_mutual_information_bits": round(tag_entropy - log2(dimension / allowed), 12),
        "six_photon_conditional_source": {
            "DOI": "10.1103/PhysRevLett.103.020504", "coincidence_per_minute": 3.7,
            "overlap_F": str(reported), "reported_error": str(error), "diagonal_overlap_ceiling": str(p_diag),
            "lower_nondiagonal_fraction_using_central_F": represented((reported - p_diag) / (1 - p_diag)),
            "lower_nondiagonal_fraction_using_F_minus_reported_error": represented((reported - error - p_diag) / (1 - p_diag)),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    output = Path(__file__).with_name("independent_results.json")
    if args.check:
        if output.read_bytes() != data:
            raise SystemExit("2394 independent result mismatch")
    else:
        with output.open("xb") as handle:
            handle.write(data)
    print("2394 independent", hashlib.sha256(data).hexdigest()[:12])
