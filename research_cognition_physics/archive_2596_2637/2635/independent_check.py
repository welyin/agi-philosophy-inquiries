"""Integrate hyperbolic mode densities and independently test same-species identifiability."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path
import numpy as np


def spectral_term(q, weyl):
    # Universal volume coefficient is -2 pi R^3; t=2 pi q times spectral parameter.
    nodes, weights = np.polynomial.legendre.leggauss(180)
    t = 25 * (nodes + 1)
    a = 2 * np.pi * q
    spectral = (t / a) ** 2
    if weyl:
        spectral = 2 * (spectral + 0.25) * np.log1p(np.exp(-t))
    else:
        spectral *= -np.log(-np.expm1(-t))
    return 25 * weights.dot(spectral) / (np.pi * a)


def positive_logz(q, weyl):
    q = F(q)
    return F(7, 1440) / q ** 3 + F(1, 48) / q if weyl else F(1, 360) / q ** 3


def renyi(q, weyl):
    return (q * positive_logz(1, weyl) - positive_logz(q, weyl)) / (q - 1)


def observations(fields, scalars):
    count = sum(d for d, h in fields)
    return (
        scalars + F(7, 4) * count,
        scalars * renyi(2, False) + count * renyi(2, True),
        scalars * renyi(3, False) + count * renyi(3, True),
        sum(d * (1 if h > 0 else -1) * h ** 4 for d, h in fields)
    )


def compute():
    b = []
    for weyl in (False, True):
        for q in (1, 2, 3):
            assert abs(spectral_term(q, weyl) - float(positive_logz(q, weyl))) < 2e-10
        b.append([str(renyi(q, weyl)) for q in (2, 3)])
    assert b == [["1/192", "1/243"], ["31/768", "17/486"]]
    weights = (8, -14, 7, -1)
    for power in (0, 1, 2):
        assert sum(weight * 2 ** (power * step) for step, weight in enumerate(weights)) == 0
    assert sum(step * weight for step, weight in enumerate(weights)) == -3
    family = [(6, 1), (3, -4), (3, 2), (2, -3), (1, 6)]
    fields = observations(family + [(2, 0)], 1)
    assert fields == observations(family + [(1, 12), (1, -12)], 1)
    g, b2, b3, d = fields
    nw = (768 * b2 - 4 * g) / 24
    assert nw == 17 and d == 420 and nw - F(abs(d), 28) == 2
    assert 1944 * b3 == 1728 * b2 - g
    # A scalar and a Weyl species with different speeds produce the same three counts.
    assert F(3, 2) + F(7, 4) * F(5, 7) == 1 + F(7, 4)
    return {"sphere_b2_b3_scalar_and_weyl": b,
            "filter_gain_at_unit_error": str(sum(map(abs, weights))),
            "outside_menu_and_neutral_same_observables": list(map(str, fields)),
            "weyl_count_and_excess": [17, 2],
            "different_inverse_speed_cubes_scalar_weyl": ["3/2", "5/7"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute()
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("2635 independent", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
