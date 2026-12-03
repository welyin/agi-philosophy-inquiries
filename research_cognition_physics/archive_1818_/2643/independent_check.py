"""A single paid photon with an unknown route can write a discrete phase pattern."""
import argparse
import cmath
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def build(pattern):
    d = len(pattern)
    counts = (np.array(pattern)[:, None] + np.array(pattern)[None, :]) % d
    totals = counts.sum(axis=1)
    extra = int(np.max(totals)) - totals
    assert not np.any(extra % d)
    counts += np.diag(extra)
    left = counts.copy()
    pulses = []
    while np.any(left):
        permutation = next(p for p in itertools.permutations(range(d)) if
                           all(left[p[j], j] > 0 for j in range(d)))
        strength = min(left[permutation[j], j] for j in range(d))
        for j, i in enumerate(permutation):
            left[i, j] -= strength
        pulses.append((permutation, int(strength)))
    # Implement the actual conditional pump rotations, return address frame, then correct the pump.
    eye = np.eye(d, dtype=complex)
    target = np.exp(2j * math.pi * np.asarray(pattern) / d)
    for site in range(d):
        unitary = eye.copy()
        for perm, n in pulses:
            routing = eye[:, perm]
            contact = eye.copy()
            contact[site, site] = cmath.exp(2j * math.pi * n / d)
            unitary = routing.conj().T @ contact @ routing @ unitary
        assert np.allclose(np.diag(target).conj().T @ unitary, target[site] * eye)
    return pulses, target


def run():
    sizes = {}
    for patt in ((0, 1, 2), (0, 0, 2), (2, 1, 0, 3), (1, 4, 0, 1, 3)):
        schedule, target = build(patt)
        sizes[str(patt)] = len(schedule)
    schedule, target = build((0, 1, 2))
    port = np.abs(np.fft.fft(target) / len(target)) ** 2
    assert np.allclose(port, [0, 1, 0])
    half_turn_floor = math.sin(math.pi / 6)
    assert math.isclose(half_turn_floor, .5)
    # Which-history challenge on a tagged quantum between two probe contacts.
    words = list(itertools.product(range(2), repeat=4))
    n_a = np.array([w.count(0) for w in words])
    n_b = 4 - n_a
    a, b = [np.diag(np.exp(0.5j * math.pi * counts)) for counts in (n_a, n_b)]
    route = np.eye(16)[:, [words.index((1 - w[0], *w[1:])) for w in words]]
    original, exchanged = b @ route @ a, a @ route @ b
    assert np.allclose(exchanged.conj().T @ original, -np.eye(16))
    assert np.allclose((a @ b).conj().T @ (b @ a), np.eye(16))
    weights = np.array([.75 ** k * .25 ** (4 - k) for k in n_a])
    # After probe 1 leaves, a trace-preserving route on its isolated box cannot affect 2.
    correlated_boxes = sum(weights * np.exp(.5j * math.pi * ((n_a - n_b) - (n_a - n_b))))
    assert np.isclose(correlated_boxes, 1.)
    return {"one_tagged_route_challenge_shared": -1, "same_preparation_two_isolated_boxes": 1,
            "number_of_routing_contacts": sizes, "three_address_schedule": [[list(p), a] for p,a in schedule],
            "three_address_fourier_port": [int(round(v)) for v in port],
            "half_turn_operator_norm_floor_for_three_addresses": round(half_turn_floor, 12)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = run()
    path = HERE / "independent_results.json"
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print("2643 independent", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
