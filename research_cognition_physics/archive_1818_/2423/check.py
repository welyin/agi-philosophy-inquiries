"""Verify conditional record probabilities, reversible alignment and code dimensions."""
import argparse
from fractions import Fraction
import json
from math import comb, gcd, sqrt
from pathlib import Path

import numpy as np


def compute():
    config = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8"))
    four, six = (comb(s, config["excitations"]) for s in config["sites"])
    d = four + six
    h = gcd(d, six)
    offsets = np.arange(0, d, h)
    n = len(offsets)
    start = np.arange(d)
    shape_counts = np.zeros(d, dtype=int)
    hit_counts = np.zeros(d, dtype=int)
    for j in offsets:
        site = (start+j) % d
        shape_counts += site < six
        hit_counts += (site >= six) & (((site+1) % d) < six)
    assert np.all(shape_counts == six//h)
    assert list(np.bincount(hit_counts)) == [d-n, n]
    # After inverse displacement, align clock addresses controlled by original site.
    for x in (0, h-1, h, six-1, six, d-1):
        aligned = ((x//h)+np.arange(n)) % n
        on_six = ((x+offsets) % d) < six
        assert np.array_equal(np.sort(aligned[on_six]), np.arange(six//h))
        hit = ((x+offsets) % d) == d-1
        assert np.array_equal((x+offsets[hit]) % d, np.full(hit.sum(),d-1))
    lam = Fraction(n,d)
    assert lam/n == Fraction(1,d)
    # Each of n occupied and n unoccupied addresses constitutes a disjoint pair.
    # Every code basis vector has the same P component and zero cross overlap.
    a = np.flatnonzero(hit_counts)
    b = np.flatnonzero(hit_counts == 0)[:n]
    assert len(set(a) | set(b)) == 2*n
    weights = float(lam)*hit_counts[a] + float(1-lam)*hit_counts[b]
    assert np.allclose(weights/n, 1/d, rtol=1e-13, atol=0)
    bell = (1+sqrt(1-1/n))/2
    return {"D": d, "six": six, "four": four, "h": h, "n": n,
            "six_effect": str(Fraction(int(shape_counts[0]), n)),
            "full_ring_hit_probability": str(Fraction(1,d)),
            "compact_clock_hit_effect_rank": int(hit_counts.sum()),
            "compact_clock_nonzero_eigenvalue": str(Fraction(1,n)),
            "largest_code_at_unbiased_nonzero_hit": n,
            "code_projection_weight": str(lam),
            "largest_code_at_no_hit": d-n,
            "tagged_Bell_return_with_compact_clock": round(bell,12)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("results.json")
    payload = (json.dumps(compute(), ensure_ascii=False, indent=2)+"\n").encode()
    if args.check or path.exists():
        assert path.read_bytes() == payload
    else:
        path.write_bytes(payload)
    print("2423 main record, recovery and code checked")


if __name__ == "__main__":
    main()
