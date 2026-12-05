"""Independently test the fine-event obstruction and the coarse transport of an entangled payload."""
import argparse
import hashlib
import itertools
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def cone(t, x):
    return t >= abs(x)


def event(dt, dx):
    return (2 * dt + dx, dt + 2 * dx)


def indecomposables():
    elements = {(t, x) for t in range(1, 11) for x in range(-t, t + 1)}
    atoms = sorted((t, x) for t, x in elements if not any(
        (t-u, x-y) in elements for u, y in elements))
    assert atoms == [(1, -1), (1, 0), (1, 1)]
    def twice_midpoint(a, b, c):
        return all(x + z == 2 * y for x, y, z in zip(a, b, c))
    permutations = [p for p in itertools.permutations(atoms) if twice_midpoint(*p)]
    assert len(permutations) == 2 and all(p[1] == (1, 0) for p in permutations)
    return {"atoms": atoms, "allowed_atom_permutations": len(permutations)}


def coarse_endpoints():
    def inverse(t, x):
        return Fraction(2*t-x, 3), Fraction(2*x-t, 3)
    holes = 0
    for t in range(81):
        for x in range(-t, t + 1):
            u, v = inverse(t, x)
            assert cone(u, v)
            is_integral = u.denominator == v.denominator == 1
            assert is_integral == ((t + x) % 3 == 0)
            if is_integral:
                assert event(u, v) == (t, x)
            else:
                holes += 1
    assert inverse(1, 1) == (Fraction(1, 3), Fraction(1, 3))
    return {"tested_micro_deadline": 80, "uncovered_fine_endpoints": holes,
            "missing_right_receipt_inverse": ["1/3", "1/3"]}


def test_micro_routes():
    # One portable input, two data rails; passive reference is the first index.
    rng = np.random.default_rng(2728)
    initial = rng.normal(size=(3, 2)) + 1j*rng.normal(size=(3, 2))
    initial /= np.linalg.norm(initial)
    codes = {-1: (-1,), 0: (1, 0), 1: (1, 1, 1)}
    tested = 0
    for length in range(1, 5):
        for word in itertools.product((-1, 0, 1), repeat=length):
            steps = [u for a in word for u in codes[a]]
            t, x = event(length, sum(word))
            assert (len(steps), sum(steps)) == (t, x)
            origin = 3 * length + 1
            state = np.zeros((3, 2, 2*origin+1), dtype=complex)
            state[:, :, origin] = initial
            port = origin
            for step in steps:
                if step:
                    next_port = port + step
                    state[:, :, [port, next_port]] = state[:, :, [next_port, port]]
                    port = next_port
            assert port == origin + x and np.allclose(state[:, :, port], initial)
            for step in reversed(steps):
                if step:
                    next_port = port - step
                    state[:, :, [port, next_port]] = state[:, :, [next_port, port]]
                    port = next_port
            assert port == origin and np.allclose(state[:, :, origin], initial)
            tested += 1
    return {"reachable_registered_word_cases": tested, "unknown_partner_dimension": 3,
            "stationary_observer_one_block_micro_clock_ticks_and_displacement": event(1,0)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = {"round": 2728, **indecomposables(), **coarse_endpoints(), **test_micro_routes()}
    raw = (json.dumps(result, indent=2) + "\n").encode()
    dest = HERE / "independent_results.json"
    if args.check:
        assert raw == dest.read_bytes()
    else:
        dest.write_bytes(raw)
    print("2728 independent verified", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
