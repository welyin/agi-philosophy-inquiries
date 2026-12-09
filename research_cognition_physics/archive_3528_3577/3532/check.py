"""Finite rank densities in six transverse matrix directions, in units of one grid spacing."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "inputs.json").read_bytes())
POWERS = (3.5, 4, 4.5, 5)


def profiles(size):
    uniform = np.ones(size) / size
    rank = np.full(size, float(CFG["rank_outer"]))
    rank[size // 4:3 * size // 4] = CFG["rank_core"]
    dense = rank / rank.sum()
    pairs = ((uniform, uniform), (dense, dense), (uniform, dense))
    return [np.correlate(a, b, "full") for a, b in pairs]


def kernels(size, impact, order):
    # y = b^2 t, s = log(y). Finite distributions factor over the six axes.
    node, weight = np.polynomial.legendre.leggauss(order)
    edges = np.arange(-33, 6, 2)
    s = (edges[:-1, None] + 1 + node).ravel()
    weight = np.tile(weight, edges.size - 1)
    y = np.exp(s)
    gap = np.arange(1 - size, size, dtype=float)
    laplace = np.exp(-np.outer(y, (gap / impact) ** 2))
    uniform, dense, mixed = np.stack(profiles(size)) @ laplace.T
    factors = np.stack((dense * uniform ** 5, mixed ** 2 * uniform ** 4))
    return {p: factors @ (weight * np.exp(p * s - y)) /
            (math.gamma(p) * impact ** (2 * p)) for p in POWERS}


def small_grid_check():
    size = 4
    b = 1.37
    ref = kernels(size, b, 16)
    uniform, dense, mixed = profiles(size)
    rows = itertools.product(range(2 * size - 1), repeat=6)
    slots = np.array(list(rows), dtype=int)
    distance2 = np.sum((slots - size + 1) ** 2, axis=1)
    weights = np.stack((dense[slots[:, 0]] * uniform[slots[:, 1:]].prod(axis=1),
                        mixed[slots[:, :2]].prod(axis=1) * uniform[slots[:, 2:]].prod(axis=1)))
    assert np.allclose(weights.sum(axis=1), 1)
    for p in POWERS:
        direct = weights @ (b * b + distance2) ** (-p)
        assert np.allclose(direct, ref[p], atol=0, rtol=2e-10)


def run():
    small_grid_check()
    output = []
    for size in CFG["sites_per_axis"]:
        inventory = (CFG["rank_core"] + CFG["rank_outer"]) * size ** 6 // 2
        b_list = sorted(set(CFG["impact_in_spacings"] +
                            [q * size for q in CFG["impact_in_widths"]]))
        for b in b_list:
            low, high = (kernels(size, b, order) for order in CFG["quadrature_orders"])
            discrepancy = max(np.max(abs(low[p] / high[p] - 1)) for p in POWERS)
            assert discrepancy < 1e-6
            k = high[4]
            slopes = 8 * b * b * high[5] / k - 1
            v = CFG["relative_velocity"]
            h = CFG["spacing"]
            impulse = -6 * v ** 3 * b * k / h ** 7
            strength = -impulse * (b * h) * (size * h) ** 6 / (math.pi ** 3 * v ** 3)
            assert 0 < k[1] / k[0] <= 1.00000001
            output.append({"sites_per_axis": size, "rank_per_array": inventory,
                           "impact_over_spacing": b, "eta": v / (b * h) ** 2,
                           "collective_loop_scale": CFG["g_squared"] * 2 * inventory / (b * h) ** 3,
                           "eikonal_rank_one_mvb": v * b * h / (2 * CFG["g_squared"]),
                           "impact_exponent_XX_XY": slopes.tolist(),
                           "potential_exponent_XX_XY": (7 * b * b * high[4.5] / high[3.5]).tolist(),
                           "impulse_XY_over_XX": float(k[1] / k[0]),
                           "impulse_per_rank_pair_XX_XY": impulse.tolist(),
                           "strength_in_sheet_units_XX_XY": strength.tolist(),
                           "quadrature_relative_difference": discrepancy})
    return output


def verify(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(verify(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(verify(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    dest = ROOT / "results.json"
    computed = run()
    if parser.parse_args().check:
        assert verify(computed, json.loads(dest.read_bytes()))
        print("3532 finite arrays, distance slopes and crossed material test verified")
    else:
        dest.write_text(json.dumps(computed, indent=2) + "\n", encoding="utf8")
