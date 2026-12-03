"""Audit the three-pair antisymmetric sector directly in the labeled color tensor basis."""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
import json
from math import comb
from pathlib import Path

import numpy as np


def pairing_matrix(dimension, pairs):
    words = list(permutations(range(pairs)))
    colors = list(product(range(dimension), repeat=pairs))
    index = {c: i for i, c in enumerate(colors)}
    vectors = np.zeros((len(colors)**2, len(words)), dtype=int)
    for column, order in enumerate(words):
        for row, left in enumerate(colors):
            right = tuple(left[j] for j in order)
            vectors[row*len(colors) + index[right], column] = 1
    return words, vectors


def parity(word):
    inversions = sum(x > y for j, x in enumerate(word) for y in word[j + 1:])
    return (-1)**inversions


def exact_integer(name, value):
    if value.denominator != 1:
        raise ValueError(f"{name} does not divide exactly")
    return int(value)


def audit():
    words, vectors = pairing_matrix(3, 3)
    signs = np.array([parity(p) for p in words])
    sign_vector = vectors @ signs
    sign_norm = int(sign_vector @ sign_vector)
    projected = sign_norm*vectors - np.outer(sign_vector, sign_vector @ vectors)
    assert np.linalg.matrix_rank(vectors) == 6 and np.linalg.matrix_rank(projected) == 5
    raw = vectors[:, 0]
    sign_probability = Fraction(int(raw @ sign_vector)**2, sign_norm*int(raw @ raw))
    assert sign_probability == Fraction(1, 27)
    two = pairing_matrix(3, 2)[1]
    assert np.linalg.matrix_rank(two) == 2

    omega = [comb(16, 6 - k) for k in range(4)]
    w4 = omega[0] + 2*omega[1] + 2*omega[2]
    w6 = omega[0] + 3*omega[1] + 6*omega[2] + 6*omega[3]
    restricted = w6 - omega[3]
    equilibrium_full = Fraction(w6, w6 + w4)
    equilibrium_cut = Fraction(restricted, restricted + w4)
    joint_tag = Fraction(omega[3], w6 + w4)
    assert exact_integer("sign sector shell", joint_tag*(w4+w6)) == 560
    # Tagging a late three-pair configuration induces a different sampling denominator.
    assert joint_tag == equilibrium_full * Fraction(6*omega[3], w6) * Fraction(1, 6)
    return {
        "full_and_cut_three_pair_ranks": [6, 5],
        "determinant_probability_on_three_new_local_pairs": str(sign_probability),
        "determinant_probability_given_uniform_three_pairs": "1/6",
        "four_face_weight_both": w4, "six_face_weights": [w6, restricted],
        "six_face_probabilities": list(map(str, [equilibrium_full, equilibrium_cut])),
        "probability_gap": str(equilibrium_full-equilibrium_cut),
        "full_run_joint_determinant_probability": str(joint_tag),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(audit(), indent=2) + "\n").encode()
    target = Path(__file__).with_name("independent_results.json")
    if args.check or target.exists():
        if target.read_bytes() != data:
            raise ValueError("Stored independent result differs")
    else:
        with target.open("xb") as result:
            result.write(data)
    print("2417 independent", sha256(data).hexdigest()[:12])
