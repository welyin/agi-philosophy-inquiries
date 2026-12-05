"""Construct the joint, fixed-energy material cycle and certify universal strobe readouts."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import pairwise
import json
from math import comb, gcd
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fixed_weight(n, k, reverse=False):
    if k == 0:
        yield 0
    elif k == n:
        yield (1 << n)-1
    elif reverse:
        for suffix in fixed_weight(n-1, k-1):
            yield (1 << (n-1)) | suffix
        yield from fixed_weight(n-1, k, True)
    else:
        yield from fixed_weight(n-1, k)
        for suffix in fixed_weight(n-1, k-1, True):
            yield (1 << (n-1)) | suffix


def swapped(word, first, second):
    if ((word >> first) ^ (word >> second)) & 1:
        return word ^ ((1 << first) | (1 << second))
    return word


def material_route(first, second, reservoir, a_sites):
    if max(first, second) < reservoir or min(first, second) < a_sites:
        return [(first, second)]
    return [(0, first), (0, second), (0, first)]


def solve():
    config = json.loads((HERE/"inputs.json").read_bytes())
    original = json.loads((HERE/config["reference"]).read_bytes())
    reservoir = config["reservoir_sites"]
    a_sites = config["branch_a_sites"]
    k = config["excitations"]
    assert a_sites == original["slots_per_branch"] and reservoir == 2*a_sites
    assert k == original["quanta_including_parked_slots_and_probe"]
    small, large = config["active_faces"]
    a, b = (list(fixed_weight(reservoir+g, k)) for g in (small, large))
    assert a[:2] == b[:2] and max(a[:2]).bit_length() <= reservoir
    tour = [(small, a[0]), (large, b[0])]
    tour.extend((large, w) for w in b[:0:-1])
    tour.extend((small, w) for w in a[1:])
    count = len(tour)
    assert count == len(set(tour)) == comb(reservoir+small, k)+comb(reservoir+large, k)
    calls = Counter()
    sectors = Counter()
    for (g, state), (next_g, dest) in pairwise(tour+tour[:1]):
        assert state.bit_count() == k and state.bit_length() <= reservoir+g
        sectors[g] += 1
        if g != next_g:
            assert state == dest and state.bit_length() <= reservoir
            calls["surface_flips"] += 1
            continue
        delta = state ^ dest
        assert delta.bit_count() == 2
        lower = (delta & -delta).bit_length()-1
        upper = delta.bit_length()-1
        route = material_route(lower, upper, reservoir, a_sites)
        for i, j in route:
            assert max(i, j) < reservoir or min(i, j) < a_sites
            state = swapped(state, i, j)
            assert state.bit_count() == k and state.bit_length() <= reservoir+g
        assert state == dest
        calls["direct" if len(route) == 1 else "via_A"] += 1
    assert calls["surface_flips"] == 2
    h = gcd(sectors[small], sectors[large])
    period = count//h
    expected = sectors[large]//h
    # Count every possible initial phase by its residue modulo the stride.
    hits = Counter(i % h for i, (g, _) in enumerate(tour) if g == large)
    assert len(hits) == h and set(hits.values()) == {expected}
    random_flip_rate = Fraction(comb(reservoir, k), 4*len(a))
    return {"shell_microstates": count, "four_six_counts": [len(a), len(b)],
            "splice_empty_faces_masks": a[:2], "verified_full_cycle_action_counts": dict(calls),
            "stride_for_shape": h, "exact_shape_offsets": period, "shape_hits": expected,
            "shape_probability_all_initials": str(Fraction(expected, period)),
            "cycle_flip_probability_given_four_at_uniform_start": str(Fraction(1, len(a))),
            "round2416_flip_probability_given_four_at_equilibrium": str(random_flip_rate),
            "trial_imbalance_uniform_full_shell_with_b_fair_bits": {
                str(bits): str(Fraction(remainder*(count-remainder), count*(1 << bits)))
                for bits in config["fair_bit_examples"] for remainder in [(1 << bits) % count]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    payload = (json.dumps(solve(), indent=2)+"\n").encode()
    path = HERE/"results.json"
    if checking or path.exists():
        if path.read_bytes() != payload:
            raise ValueError("Stratified clock and reservoir cycle results changed")
    else:
        with path.open("xb") as stream:
            stream.write(payload)
    print("2420 main", sha256(payload).hexdigest()[:12])
