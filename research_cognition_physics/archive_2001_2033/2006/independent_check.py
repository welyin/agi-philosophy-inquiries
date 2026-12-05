"""Repeated birth contact with two finite stocks and two physical wiring rules."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def next_contact(c, a, b):
    if a == b and c != a:
        return a, c, c
    return c, a, b


def check_material_gate():
    original = runpy.run_path(str(HERE / "../../archive_1818_1854/1824/check.py"))
    birth, _ = original["original"]()
    y = original["Y"]
    doubled = np.kron(birth, np.eye(2))
    interchange = np.eye(4)[[0, 2, 1, 3]]
    # Compress C,B to their actual parent, exchange the two A signs, re-expand.
    gate = doubled @ interchange @ doubled.conj().T + np.eye(8) - doubled @ doubled.conj().T
    np.testing.assert_allclose(gate.conj().T @ gate, np.eye(8), atol=2e-13)
    _, basis = np.linalg.eigh(y)
    for c, a, b in product(range(2), repeat=3):
        out_c, out_a, out_b = next_contact(c, a, b)
        before = np.kron(np.kron(basis[:, c], basis[:, b]), basis[:, a])
        after = np.kron(np.kron(basis[:, out_c], basis[:, out_b]), basis[:, out_a])
        np.testing.assert_allclose(abs(np.vdot(after, gate @ before)), 1, atol=2e-13)
        assert (c+a, c+b) == (out_c+out_a, out_c+out_b)


def repeat_prob(p, up, down, ticks):
    for _ in range(ticks):
        p = (1-p)*up + p*(1-down)
    return p


def inspect_small_stocks(n):
    # Check the marginal recurrence in every microstate, without assuming equilibrium.
    for state in product(range(2), repeat=2*n+1):
        c = state[0]
        a, b = state[1:1+n], state[1+n:]
        k, ell = c+sum(a), c+sum(b)
        matches = sum(x == y for x, y in zip(a, b))
        units = c + sum(x*y for x, y in zip(a, b))
        differences = tuple(x-y for x, y in zip(a, b))
        independent_count = paired_count = 0
        for i, j in product(range(n), repeat=2):
            out, moved_a, moved_b = next_contact(c, a[i], b[j])
            assert (k, ell) == (out+sum(a)-a[i]+moved_a, out+sum(b)-b[j]+moved_b)
            independent_count += out
            if i == j:
                assert moved_a-moved_b == differences[i]
                paired_count += out
        expected_free = k*ell if c == 0 else n*n-(n-k+1)*(n-ell+1)
        expected_paired = units if c == 0 else n-(matches-units+1)
        assert independent_count == expected_free and paired_count == expected_paired
    return 2**(2*n+1)


def calculate():
    check_material_gate()
    sizes = {str(n): inspect_small_stocks(n) for n in range(1, 5)}
    n, k, ell = 12, 3, 4
    up, down = F(k*ell, n*n), F((n-k+1)*(n-ell+1), n*n)
    free_limit = up/(up+down)
    counts = [comb(n, k-c)*comb(n, ell-c) for c in (0, 1)]
    assert free_limit == F(counts[1], sum(counts)) == F(2, 17)
    data = {}
    for overlaps in range(4):  # initial C=0, overlaps=# of ++ in the two named stocks
        matches = n-k-ell+2*overlaps
        rise, fall = F(overlaps, n), F(matches-overlaps+1, n)
        root = 1-rise-fall
        limit = rise/(rise+fall)
        values = [repeat_prob(F(0), rise, fall, t) for t in (1, 2, 8)]
        assert all(p == limit*(1-root**t) for p, t in zip(values, (1, 2, 8)))
        data[overlaps] = [*values, limit]
    fixed = data[1]
    mixed = [(x+y)/2 for x, y in zip(data[0], data[2])]
    # Joint preparation has E[z]=1. Its elementary extreme distributions are
    # point mass at 1 and the unique mixtures of 0 with 2 or 3 of mean 1.
    extreme = [fixed, mixed, [(2*x+y)/3 for x, y in zip(data[0], data[3])]]
    intervals = [[min(v[i] for v in extreme), max(v[i] for v in extreme)] for i in (1, 3)]
    assert intervals == [[F(1,12), F(1,9)], [F(1,12), F(1,8)]]
    assert fixed[:2] == [F(1, 12), F(1, 9)]
    assert mixed[:2] == [F(1, 12), F(7, 72)]
    assert (fixed[-1], mixed[-1]) == (F(1, 8), F(1, 10))
    def pair_hist(z):
        return [F(x, n) for x in (n-k-ell+z, ell-z, k-z, z)]
    assert pair_hist(1) == [(u+v)/2 for u, v in zip(pair_hist(0), pair_hist(2))]
    encode = lambda row: [str(p) for p in row]
    return {
        "checked_signed_input_columns": 8, "exhaustive_stock_microstates_by_n": sizes,
        "finite_pool_n_K_L": [n, k, ell],
        "fraction_order": ["tick_1", "tick_2", "tick_8", "stationary"],
        "same_named_input_pair_00_01_10_11": encode(pair_hist(1)),
        "unrestricted_independent_address_draw": encode([
            *[repeat_prob(F(0), up, down, t) for t in (1, 2, 8)], free_limit]),
        "shell_multiplicities_Cminus_Cplus": counts,
        "fixed_pair_same_totals_by_initial_double_plus": {str(z): encode(v) for z, v in data.items()},
        "fixed_pair_one_overlap": encode(fixed),
        "fixed_pair_zero_or_two_overlaps": encode(mixed),
        "compared_difference_at_two_ticks": str(fixed[1]-mixed[1]),
        "sharp_interval_over_all_mean_one_at_tick_two_and_equilibrium": [encode(x) for x in intervals],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    encoded = (json.dumps(calculate(), indent=2) + "\n").encode()
    path = HERE / "independent_results.json"
    if args.check:
        if path.read_bytes() != encoded:
            raise SystemExit("Finite stock check differs")
    else:
        path.write_bytes(encoded)
    print("2006 independent", hashlib.sha256(encoded).hexdigest()[:12])
