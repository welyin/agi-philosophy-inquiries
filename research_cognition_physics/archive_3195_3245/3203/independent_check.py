"""Harmonic support for one verified two-exchange leakage path, in Jzz units."""
import argparse
from collections import Counter
from itertools import product, permutations
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
FIRST = json.loads((HERE.parent / "3199/inputs.json").read_text(encoding="utf-8"))
B0, C = .08, .01
STEPS = ((9, 10), (66, 67))


def geometry():
    sites = [tuple(4 * i + x for i, x in zip(cell, basis))
             for cell in product(range(2), repeat=3)
             for basis in FIRST["sublattice_origins"]]
    bends = {}
    edges = []
    for u, lattice in enumerate(sites.copy()):
        for step in FIRST["bond_vectors"]:
            pos = tuple((x + s) % 8 for x, s in zip(lattice, step))
            if pos not in bends:
                bends[pos] = len(sites)
                sites.append(pos)
            edges.append((u, bends[pos]))
    return sites, np.asarray(edges)


def charge(initial, steps, edges):
    bits = np.asarray(initial, dtype=int).copy()
    for i, j in steps:
        assert bits[i] != bits[j] and len(set(edges[i]) & set(edges[j])) == 1
        bits[[i, j]] = bits[[j, i]]
    return np.bincount(np.where(bits, edges[:, 0], edges[:, 1]), minlength=64) - 2


def fields(q, edges):
    local = q**2
    return np.asarray(local, float), np.asarray(local[edges].sum(axis=1), float)


def relaxed(state):
    local, shared = state
    return .5 * local.sum() - B0 * (local @ local) - C / 2 * (shared @ shared)


def norm_dot(initial, mid, final):
    left, right = initial - mid, final - mid
    return (left @ left + right @ right) / 2, left @ right


def nodes(n, end):
    roots, weights = np.polynomial.legendre.leggauss(n)
    return (1 + roots) * end / 2, weights * end / 2


def calculate():
    sites, edges = geometry()
    bits = list(FIRST["expected_final_bits_in_edge_order"])
    original = charge(bits, (), edges)
    final = charge(bits, STEPS, edges)
    assert np.array_equal(final, charge(bits, reversed(STEPS), edges))
    assert {i: int(final[i] - original[i]) for i in np.flatnonzero(final-original)} == {32:-1, 43:1}
    initial_fields, final_fields = fields(original, edges), fields(final, edges)
    assert abs(relaxed(initial_fields) - relaxed(final_fields)) < 1e-12
    gaps, raw = [], []
    for step in STEPS:
        mid = fields(charge(bits, (step,), edges), edges)
        gaps.append(relaxed(mid) - relaxed(initial_fields))
        raw.append(np.asarray([norm_dot(x,m,z) for x,m,z in zip(initial_fields,mid,final_fields)]))
    assert np.allclose(gaps, [.08,.72])
    static = sum(1 / gap for gap in gaps)
    points, weights = nodes(224, 42)
    points2, weights2 = nodes(152, 42)
    times, time_weights = nodes(160, 8)
    freq_cases = []
    for ev, ee in [(.05,.05),(.2,.2),(1.,1.),(4.,4.),(.2,1.),(1.,.2)]:
        freqs = np.array([ev, ee])
        scales = np.array([B0/ev, C/(2*ee)])
        k_total, timed = 0, 0j
        paths = []
        for gap, norm in zip(gaps, raw):
            offset = scales @ norm[:,0]
            dots = scales * norm[:,1]
            def integrand(grid):
                return np.exp(-offset - grid + dots @ np.exp(-freqs[:,None] * grid / gap))
            full = (weights @ integrand(points)) / gap
            assert abs(full - (weights2 @ integrand(points2))/gap) < 2e-9
            if ev == ee:
                term, series = 1., 0.
                for n in range(160):
                    series += term / (gap + n*ev)
                    term *= sum(dots) / (n+1)
                assert abs(math.exp(-offset)*series-full) < 2e-10
            amplitude_kernel = np.exp(-offset - 1j * gap * times +
                                       dots @ np.exp(-1j*freqs[:,None]*times))
            time_piece = time_weights @ ((8-times)*amplitude_kernel)
            # Sum the same finite-time amplitude in the number basis independently.
            number_sum = 0j
            v_weight = math.exp(-offset)
            for v in range(33):
                weight = v_weight
                for e in range(33-v):
                    x = gap + v*ev + e*ee
                    number_sum += weight * (-np.expm1(-8j*x)-8j*x)/x**2
                    weight *= dots[1]/(e+1)
                v_weight *= dots[0]/(v+1)
            d = sum(abs(dots))
            tail = 32 * math.exp(-offset) * d**33/math.factorial(33)/(1-d/34)
            assert tail < 1e-18 and abs(number_sum-time_piece) < 2e-12
            timed += number_sum
            k_total += full
            paths.append(dict(full_resolvent=full, intermediate_ground_only=math.exp(-offset)/gap))
        # Two isolated, addressed exchange terms: odd Dyson orders connect opposite parity only.
        g, time = .01, 8
        remainder = math.cosh(2*g*time) - 1 - (2*g*time)**2/2
        leading = g**2 * abs(timed)
        freq_cases.append(dict(energies=[ev,ee], paths=paths, total_resolvent=k_total,
                               fraction_of_static=k_total/static,
                               amplitude_abs_at_8_leading=leading,
                               probability_at_8_certified=[max(0,leading-remainder)**2,
                                                            (leading+remainder)**2]))
    # Preserve orientation of the isolated +2/+1 pair during a nearest fcc translation.
    # Geometric overlaps are evaluated only when both destinations are vacant in the prepared matter.
    start = [0,32]
    classes = Counter()
    vacant = Counter()
    lookup = {tuple(pos): i for i,pos in enumerate(sites)}
    for a,b in permutations(FIRST["bond_vectors"], 2):
        shift = np.subtract(a,b)
        dest = [lookup[tuple((np.asarray(sites[i])+shift) % 8)] for i in start]
        assert len(set(start+dest)) == 4
        diff = np.zeros(64)
        diff[start] = [-4,-1]
        diff[dest] = [4,1]
        vertex = int(diff @ diff)
        edge = diff[edges].sum(axis=1)
        key = (vertex,int(edge @ edge))
        classes[key] += 1
        if not np.any(original[dest]):
            vacant[key] += 1
    assert classes == {(34,144):6, (34,152):6} and len(vacant) == 2
    translations = [dict(source_norms=list(key), count=n, vacant_count=vacant[key],
                         endpoint_ground_probability_at_0p2=math.exp(-(B0*key[0]+C*key[1]/2)/.2))
                    for key,n in sorted(classes.items())]
    return dict(round=3203, input_round=3199, static_sum=static, gaps=gaps,
                integer_norms_and_dot_products=[x.tolist() for x in raw],
                frequency_tests=freq_cases, translated_pair=translations,
                mechanical_probability_ratio_at_0p2=math.exp(4*C/.2))


def stable(obj):
    if isinstance(obj, dict):
        return {k:stable(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [stable(v) for v in obj]
    if isinstance(obj, float):
        return float(format(obj, ".9g"))
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    out = HERE / "independent_results.json"
    data = stable(calculate())
    if parser.parse_args().check:
        assert data == json.loads(out.read_text(encoding="utf-8"))
        print("3203 independent support and two-path checks passed")
    else:
        out.write_text(json.dumps(data,indent=2) + "\n", encoding="utf-8")
