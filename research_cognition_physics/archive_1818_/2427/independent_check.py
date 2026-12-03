"""Robust four-ray certificate for total energy normalized to one."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def normalize_rows(vectors):
    return vectors / np.linalg.norm(vectors, axis=1)[:, None]


def observed(weights, rays):
    first = weights @ rays
    second = rays.T @ (weights[:, None] * rays)
    return np.linalg.norm(first), np.linalg.norm(second - np.eye(3) / 3, 2)


def bounds(a, b):
    delta = (3 * b + np.sqrt(9 * b * b + 12 * a * a)) / 2
    assert 0 <= delta < 1
    low_weight, high_weight = (1 - delta) / 4, (1 + delta) / 4
    tolerance = 4 * delta / (3 * (1 - delta))
    low_cos = max(-1., -1 / 3 - tolerance)
    high_cos = min(1., -1 / 3 + tolerance)
    return dict(delta=delta, weights=[low_weight, high_weight],
                cosine=[low_cos, high_cos],
                mass=[low_weight * np.sqrt(2 * (1 - high_cos)),
                      high_weight * np.sqrt(2 * (1 - low_cos))],
                beta=[np.sqrt(max(0., (1 + low_cos) / 2)),
                      np.sqrt(1 - (1 - high_cos) * (1 - delta ** 2) / 2)])


def verify(weights, rays, interval):
    def inside(value, window):
        assert window[0] - 1e-11 <= value <= window[1] + 1e-11
    for w in weights:
        inside(w, interval["weights"])
    for i, j in combinations(range(4), 2):
        d = rays[i] @ rays[j]
        inside(d, interval["cosine"])
        mass = np.sqrt(2 * weights[i] * weights[j] * (1 - d))
        inside(mass, interval["mass"])
        inside(np.linalg.norm(weights[i] * rays[i] + weights[j] * rays[j]) /
               (weights[i] + weights[j]), interval["beta"])


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    return round(float(obj), 10)


def compute():
    tetra = np.array([[1, 1, 1], [1,-1,-1], [-1,1,-1], [-1,-1,1]]) / np.sqrt(3)
    weights = np.array([.25, .25, .25, .25])
    verify(weights, tetra, bounds(*observed(weights, tetra)))
    calibrated = bounds(.01, .015)
    missed = .01
    four = bounds((.01 + missed) / (1 - missed),
                  (.015 + 2 * missed / 3) / (1 - missed))
    perturbed = normalize_rows(tetra + np.array([[.004, .002, 0], [0,-.002,.003],
                                                [.002,0,-.003], [0,.004,.001]]))
    shifted = weights + np.array([.002, -.001, -.002, .001])
    a, b = observed(shifted, perturbed)
    assert a < .01 and b < .015
    verify(shifted, perturbed, calibrated)
    random = np.random.default_rng(2427)
    for _ in range(100):
        w = .25 + random.uniform(-.01,.01,4)
        w /= sum(w)
        n = normalize_rows(tetra + random.normal(0,.015,(4,3)))
        verify(w,n,bounds(*observed(w,n)))
    bipyramid = np.array([[0,0,1],[0,0,-1],[1,0,0],
                          [-.5,np.sqrt(3)/2,0],[-.5,-np.sqrt(3)/2,0]])
    five_weights = np.array([1/6,1/6,2/9,2/9,2/9])
    assert max(observed(five_weights,bipyramid)) < 1e-12
    # Dropping one well-calibrated polar ray changes the resolved moments.
    remain = five_weights[1:] / (1 - five_weights[0])
    partial = observed(remain,bipyramid[1:])
    assert np.allclose(partial,[.2,2/15])
    return rounded({"four_observed_a_b": [a,b], "example_error_bars": calibrated,
                    "bar_if_one_percent_unseen_relative_to_resolved_energy": four,
                    "five_ray_full_a_b": list(observed(five_weights,bipyramid)),
                    "five_ray_missing_north_a_b": list(partial)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = HERE / "independent_results.json"
    result = compute()
    if args.check or target.exists():
        if result != json.loads(target.read_bytes()):
            raise SystemExit("stored result mismatch")
    else:
        target.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print("PASS", hashlib.sha256(target.read_bytes()).hexdigest()[:12])
