"""Test whether independent state labels would resolve the 2021 mass-fit branches."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def tag_probability(error, low_weight, target_high, independent):
    # For two correct signs with only fixed marginal errors, the worst-case
    # simultaneous true and false acceptance have different correlations.
    true = (1 - error) ** 2 if independent else 1 - 2 * error
    false = error ** 2 if independent else error
    correct, incorrect = (1., low_weight) if target_high else (low_weight, 1.)
    return correct * true / (correct * true + incorrect * false)


def rotational_projectors():
    phi = (1 + np.sqrt(5)) / 2
    axes = np.array([(0, 1, phi), (0, 1, -phi), (1, phi, 0),
                     (1, -phi, 0), (phi, 0, 1), (phi, 0, -1)])
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    # Real Cartesian spin-2 tensors, embedded in all nine matrix entries.
    states = np.stack([np.sqrt(1.5) * (np.outer(n, n) - np.eye(3) / 3).ravel()
                       for n in axes])
    gram = states @ states.T
    np.testing.assert_allclose(gram, 1.2 * np.eye(6) - .2 * np.ones((6, 6)), atol=2e-15)
    support = np.linalg.svd(states, full_matrices=False)[2][:5]
    projectors = [np.outer(support @ state, support @ state) for state in states]
    np.testing.assert_allclose(sum(projectors) / 6, np.eye(5) / 5, atol=2e-15)
    return projectors


def calculate():
    # Values from the three 5-ms uncorrected R00 assignments, as printed
    # in Fink & Myers (2021), in units of 1e-13 relative to 0.999231659.
    mass_offsets = np.array([9712, 9589, 9550])
    projectors = rotational_projectors()
    old = np.array([1, 1j, 0, 1, 1], dtype=complex) / 2
    for count in (1, 2, 3):
        dark = 0.
        for seq in itertools.product(projectors, repeat=count):
            vec = old
            for projector in seq:
                vec = projector @ vec
            dark += float(np.vdot(vec, vec).real) / 6 ** count
        np.testing.assert_allclose(dark, 5. ** -count, atol=1e-14)
    odd = {k: round(tag_probability(.05, .4, True, flag), 9)
           for k, flag in (("independent", True), ("marginals_only", False))}
    even = {k: round(tag_probability(.01, .07, False, flag), 9)
            for k, flag in (("independent", True), ("marginals_only", False))}
    return {"mass_branch_separation_from_high_in_parts_per_trillion":
                ((mass_offsets[0] - mass_offsets[1:]) / 10).tolist(),
            "odd_tag_pair_high_probability_lower_bound_at_5pct": odd,
            "even_tag_pair_even_probability_lower_bound_at_1pct": even,
            "rotational_dark_effect_eigenvalues_N2": [.2] * 5,
            "three_ideal_dark_probability_N2": round(5. ** -3, 9),
            "three_ideal_dark_probability_N0": 1.}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opt = parser.parse_args()
    result = calculate()
    if opt.check:
        assert result == json.loads(Path(__file__).with_name("independent_results.json").read_bytes())
        print("2200 verified mass-fit tag bounds and independent six-axis rotational holdout")
    else:
        print(json.dumps(result, indent=2))
