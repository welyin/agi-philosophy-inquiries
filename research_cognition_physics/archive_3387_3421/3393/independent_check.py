"""Certified two-flavour influence bound after exact resummation of backtracks."""
import argparse
import json
from fractions import Fraction as F
from itertools import product
from math import comb, log, sqrt
from pathlib import Path

import numpy as np


def counts(order):
    central = [comb(2 * j, j) for j in range(order // 2 + 1)]
    moments = []
    for m in range(len(central)):
        projections = sum(comb(m, j) ** 2 * central[j] * central[m - j]
                          for j in range(m + 1))
        moments.append(central[m] * projections)
    older, last = [2], [0, 1]
    closed = [0]
    for n in range(2, order + 1):
        new = [0] + last
        for i, coefficient in enumerate(older):
            new[i] -= 7 * coefficient
        if n % 2 == 0:
            total = 6 + sum(x * moments[i] for i, x in enumerate(new[::2]))
            assert total >= 0 and total % 8 == 0
            closed.append(total)
        older, last = last, new
    for n in (4, 6):
        direct = 0
        for tail in product(range(8), repeat=n - 1):
            path = (0,) + tail
            if any(path[i] == (path[i-1] ^ 1) for i in range(n)):
                continue
            direct += all(path.count(2 * j) == path.count(2 * j + 1) for j in range(4))
        assert closed[n // 2] == 8 * direct
    return moments, closed


def polynomial(series, x):
    value = F(0)
    for coefficient in reversed(series):
        value = value * x + coefficient
    return value


def upper_decimal(x, places=10):
    unit = 10 ** places
    ticks = (x.numerator * unit + x.denominator - 1) // x.denominator
    return f"{ticks // unit}.{ticks % unit:0{places}d}"


def estimate(kappa, t, order, moments, closed):
    kappa, t = F(kappa), F(t)
    # The float is only a candidate. The rational inequalities certify the enclosure.
    guess = 2 * float(kappa) / (1 + sqrt(1 - 28 * float(kappa) ** 2))
    u = F(int(guess * 10**12) + 1, 10**12)
    assert kappa * (1 + 7 * u**2) <= u and 7 * u**2 < 1
    flavours = 2
    s = t**2
    head_counts = closed[:order // 2 + 1]
    head = F(flavours, 4) * (
        (s + 1) * polynomial(head_counts, u**2 * s)
        - 2 * s * polynomial(head_counts, u**2)
    ) / (s - 1)
    p = F(moments[order // 2], 8**order)
    coeff = 2 * p + F(2, 7**(order // 2 + 1)) + F(6, 7**(order + 2))
    y = 7 * u * t
    assert 0 < y < 1
    tail = flavours * coeff * y**(order + 2) * (
        (order + 1) / (1 - y**2) + 2 * y**2 / (1 - y**2)**2)
    c = head + tail
    assert c < 1
    r = 24 if kappa == F("0.1") else 1000
    max_flavours = (2*c.denominator - 1) // c.numerator
    return {"kappa": float(kappa), "weight_t": float(t), "K": order,
            "u_upper": upper_decimal(u, 12), "row_head_upper": upper_decimal(head),
            "row_tail_upper": upper_decimal(tail), "row_upper": upper_decimal(c),
            "inverse_rate": round(1 / (2 * log(float(t))), 9),
            "certified_integer_flavours_through": max_flavours,
            "row_at_that_count_upper": upper_decimal(c * max_flavours / 2),
            "distance": r, "cov_upper": upper_decimal(4 / ((1 - c) * t**(2*r)), 14)}


def two_site_axes_torus(angle, kappa):
    # Keep both parallel bonds per axis separately on each periodic length-two line.
    vertices, arcs = 16, []
    for v in range(vertices):
        for axis in range(4):
            w = v ^ (1 << axis)
            phase = np.exp(1j * angle) if v == 0 and axis == 0 else 1
            arcs.extend([(v, w, phase), (w, v, phase.conjugate())])
    adjacency = np.zeros((vertices, vertices), dtype=complex)
    arc_matrix = np.zeros((len(arcs), len(arcs)), dtype=complex)
    for i, (v, w, phase) in enumerate(arcs):
        adjacency[v, w] += phase
        for j, (v2, _, phase2) in enumerate(arcs):
            if w == v2 and j != (i ^ 1):
                arc_matrix[i, j] = phase2
    u = 2 * kappa / (1 + sqrt(1 - 28 * kappa**2))
    values = []
    for scale, matrix in ((kappa, adjacency), (u, arc_matrix)):
        sign, ld = np.linalg.slogdet(np.eye(len(matrix)) - scale * matrix)
        assert abs(sign - 1) < 1e-11
        values.append(ld)
    return np.array(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cases = [(".1", "1.2", 40), (".1", "1.28", 80),
             (".124", "1.003", 160), (".124", "1.007", 400),
             (".1", "1.2", 80), (".124", "1.001", 720)]
    moments, closed = counts(max(case[-1] for case in cases))
    rows = [estimate(*case, moments, closed) for case in cases]
    diff = two_site_axes_torus(.7, .124) - two_site_axes_torus(0, .124)
    assert abs(diff[0] - diff[1]) < 1e-11 and diff[0] > .01
    result = {"method": "cyclic nonbacktracking determinant; rational upper bounds",
              "periods": "even, each longer than the stated cutoff",
              "cyclic_nonbacktracking_counts_n_4_6_8_10": closed[2:6],
              "bounds": rows,
              "single_link_flux_test": {"periods": [2]*4, "kappa": .124, "angle": .7,
                  "site_logdet_change_per_flavour": round(float(diff[0]), 10),
                  "arc_logdet_change_per_flavour": round(float(diff[1]), 10)}}
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == result
        print("3393 independent check passed")
    else:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
