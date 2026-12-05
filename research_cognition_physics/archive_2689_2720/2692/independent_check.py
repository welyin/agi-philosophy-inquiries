"""Certify finite angle obstructions in a prime field and construct positive menu filters."""
import argparse
import json
from math import comb
from pathlib import Path

import numpy as np


PRIME = 1000000009
BASE = next(k for k in range(2, 60) if pow(k, (PRIME - 1) // 2, PRIME) == PRIME - 1)
MOD_I = pow(BASE, (PRIME - 1) // 4, PRIME)
assert MOD_I**2 % PRIME == PRIME - 1


def rank(matrix):
    a = [row.copy() for row in matrix]
    r = 0
    for col in range(len(a[0])):
        pivot = next((i for i in range(r, len(a)) if a[i][col] % PRIME), None)
        if pivot is None:
            continue
        a[r], a[pivot] = a[pivot], a[r]
        inv = pow(a[r][col] % PRIME, -1, PRIME)
        a[r] = [v * inv % PRIME for v in a[r]]
        for i in range(len(a)):
            if i != r:
                coeff = a[i][col]
                a[i] = [(u - coeff * v) % PRIME for u, v in zip(a[i], a[r])]
        r += 1
        if r == len(a):
            break
    return r


def finite_witness(n):
    m = 2 * n + 2
    scale = 16 * m
    roots = [((scale + MOD_I * j) * pow((scale - MOD_I * j) % PRIME, -1, PRIME))
             % PRIME for j in range(1, m + 1)]
    assert len(set(roots)) == m
    rows = [[pow(w, 2 * k, PRIME) for k in range(n + 1)]
            + [(-pow(w, 2 * k + 1, PRIME)) % PRIME for k in range(n + 1)] for w in roots]
    assert rank(rows) == m
    return {"programs": n, "tests": m, "exact_modular_rank": m}


def positive_filter(n):
    m = 2 * n + 1
    t = np.arange(1, m + 1) / (16 * m)
    roots = (1 + 1j * t) / (1 - 1j * t)
    # Ascending powers w^j; F(w)=b(w^2)-w*a(w^2).
    f = np.polynomial.polynomial.polyfromroots(roots)
    b = f[::2]
    a = -f[1::2]
    weights = np.sqrt([comb(n, k) / 2**n for k in range(n + 1)])
    gate = np.stack([a / weights, b / weights])
    gate /= np.linalg.norm(gate, ord=2)
    success = []
    for w in roots:
        program = weights * (w**2)**np.arange(n + 1)
        vec = gate @ program
        p = float(np.vdot(vec, vec).real)
        target = np.array([1, w]) / np.sqrt(2)
        conditional_fidelity = abs(np.vdot(target, vec))**2 / p
        assert 0 < p <= 1 + 1e-12 and abs(1 - conditional_fidelity) < 2e-12
        success.append(p)
    return {"programs": n, "menu": m, "minimum_success_for_this_filter": round(min(success), 10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    result = {"round": 2692, "prime": PRIME, "mod_i": MOD_I,
              "finite_angle_obstructions": [finite_witness(n) for n in (0, 1, 2, 3, 5, 8, 16)],
              "one_smaller_menu": [positive_filter(n) for n in (0, 1, 2, 3, 5)]}
    target = Path(__file__).with_name("independent_results.json")
    if checking:
        assert json.loads(target.read_text(encoding="utf-8")) == result
    else:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("2692 independent:", len(result["finite_angle_obstructions"]), "exact ranks; 5 filters")
