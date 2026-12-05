"""Quaternion check and exact modular finite-task query witness."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def mult(a, b):
    return np.r_[a[0] * b[0] - a[1:] @ b[1:],
                 a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])]


def conj(a):
    return a * np.array([1, -1, -1, -1])


def turn(axis, r):
    return np.r_[np.cos(r), np.asarray(axis) * np.sin(r)]


def transform(u, t):
    a = turn([0, 0, 1], t * np.pi / 6)
    c = turn([0, 1, 0], t * np.pi / 4)
    result = np.array([1., 0., 0., 0.])
    for q in (c, a, u, conj(a), conj(a), u, a, conj(u), conj(c)):
        result = mult(result, q)
    return result


def rank_mod(rows, p):
    a = [[v % p for v in row] for row in rows]
    r = 0
    for k in range(len(a[0])):
        available = next((i for i in range(r, len(a)) if a[i][k]), None)
        if available is None:
            continue
        a[r], a[available] = a[available], a[r]
        pivot = pow(a[r][k], -1, p)
        pivot_row = [(v * pivot) % p for v in a[r]]
        for i in range(r + 1, len(a)):
            factor = a[i][k]
            a[i] = [(v - factor * w) % p for v, w in zip(a[i], pivot_row)]
        r += 1
        if r == len(a):
            break
    return r


def finite_witness(k, count=13):
    prime = 1000003
    rows = []
    for j in range(1, count + 1):
        z = j * pow(100000, -1, prime) % prime
        c, s = 1-z*z, 2*z
        targets = [2*c**3+3*c*s*s, -c*s*s, s**3, s**3]
        monomials = [pow(z, l, prime) for l in range(2*k+1)]
        for h in (1, 2, 3):
            row = [0] * (4 * len(monomials))
            for l, m in enumerate(monomials):
                row[l] = -targets[h] * m
                row[h*len(monomials)+l] = targets[0] * m
            rows.append(row)
    variables = 4 * (2*k+1)
    return variables, rank_mod(rows, prime)


def review():
    err = 0.
    for r in np.linspace(-0.71, 0.64, 37):
        c, s = np.cos(r), np.sin(r)
        target = np.array([2*c**3 + 3*c*s*s, -np.sqrt(3)*c*s*s,
                           np.sqrt(3)*s**3, s**3]) / 2
        err = max(err, np.max(np.abs(transform(turn([1, 0, 0], r), 1) - target)))
    assert err < 1e-13
    ranks = {str(k): list(finite_witness(k)) for k in (0, 1, 2, 3)}
    assert all(ranks[str(k)][0] == ranks[str(k)][1] for k in (0, 1, 2))
    assert ranks["3"] == [28, 27]
    rng = np.random.default_rng(548112)
    max_ratio = 0.
    for _ in range(96):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        u = turn(n, rng.uniform(1e-4, 1/41))
        ffu = transform(transform(u, 1), 1)
        max_ratio = max(max_ratio, np.linalg.norm(ffu[1:]) / np.linalg.norm(u[1:]))
        assert np.max(np.abs(transform(u, 0) - u)) < 1e-13
    # Uniform analytic bound 81 r²/(2 sin r), increasing on this interval.
    rmax = 1/41
    uniform = 81*rmax*rmax / (2*np.sin(rmax))
    assert max_ratio < uniform < 1
    return {"round": 2713, "axial_polynomial_error": "<1e-13", "exact_modular_prime": 1000003,
            "rational_tan_half_angles": "j/100000, j=1,...,13", "variables_and_integer_matrix_rank": ranks,
            "minimum_integral_forward_or_inverse_uses_for_this_update": 3,
            "checked_radius": "1/41", "uniform_two_step_radial_ratio_bound": round(float(uniform), 10),
            "largest_sampled_ratio": round(float(max_ratio), 10)}


if __name__ == "__main__":
    content = json.dumps(review(), indent=2) + "\n"
    path = Path(__file__).with_name("independent_results.json")
    if "--check" in sys.argv:
        assert path.read_text(encoding="utf8") == content
    else:
        path.write_text(content, encoding="utf8")
    print(hashlib.sha256(content.encode()).hexdigest()[:12])
