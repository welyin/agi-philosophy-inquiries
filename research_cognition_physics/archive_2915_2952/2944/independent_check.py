"""Independent two-body check with physical momenta and positive thermal moments."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def make_station():
    c = json.loads((HERE.parent / "2935" / "inputs.json").read_bytes())
    q = 2 * math.pi * c["mode"] / c["length"]
    recoil = 2 * math.pi * c["support_momentum_index"] / c["length"]
    occupancies = np.asarray(c["photon_occupancies_at_excited"])
    g = c["leg_half_gaps"] / np.sqrt(1 + occupancies)
    basis = [pair for pair in itertools.product(range(3), repeat=2) if pair != (2, 2)]
    h = np.zeros((len(basis), len(basis)))
    for i, state in enumerate(basis):
        photons = occupancies + [state.count(0), state.count(1)]
        support_p = recoil - (photons[0] - photons[1]) * q
        h[i, i] = (support_p ** 2 / (2 * c["support_mass"])
                   + state.count(2) * c["excitation_detuning"]
                   + state.count(1) * c["initial_g2_energy"])
        for which, label in enumerate(state):
            if label != 2 and 2 not in state:
                target = list(state)
                target[which] = 2
                j = basis.index(tuple(target))
                h[i, j] = h[j, i] = g[label] * np.sqrt(photons[label])
    h -= np.eye(len(basis)) * h[0, 0]
    levels, vectors = np.linalg.eigh(h[1:, 1:])
    return levels, abs(vectors.T @ h[1:, 0]) ** 2, h


def i0_scaled(x):
    y = np.asarray(x)
    result = np.empty_like(y)
    small = y < 70.0
    result[small] = np.exp(-y[small]) * np.i0(y[small])
    yy = y[~small]
    series = np.ones_like(yy)
    term = np.ones_like(yy)
    for k in range(1, 10):
        term *= (2 * k - 1) ** 2 / (8 * k * yy)
        series += term
    result[~small] = series / np.sqrt(2 * math.pi * yy)
    return result


def laplace_integral(order, cos_half, binding=0.0, jhop=0.1):
    x, w = np.polynomial.legendre.leggauss(order)
    v = (1 + x) / 2
    time = 1 / v ** 2 - 1
    density = i0_scaled(time) ** 2 * i0_scaled(cos_half * time)
    # Minus the open resolvent below threshold.
    return float(w @ (density * np.exp(-time * binding / (4 * jhop)) / v ** 3)) / (4 * jhop)


def inv_vertex(energy, levels, weights):
    bright = weights > 1e-14
    return 1 / np.sum(weights[bright] / (energy - levels[bright]))


def root(func, lo, hi):
    flo, fhi = func(lo), func(hi)
    assert flo * fhi < 0, (lo, hi, flo, fhi)
    for _ in range(60):
        mid = (lo + hi) / 2
        if func(mid) * flo > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def bulk(k, j, levels, weights, dispersion=0.0):
    c = math.cos(k / 2)
    edge_factor = 4 * (2 + c)
    edge = -j * edge_factor
    levels = levels + 2 * dispersion * (1 - math.cos(k))
    const = laplace_integral(150, c, jhop=1)
    assert abs(const - laplace_integral(95, c, jhop=1)) < 1e-11
    low_j = -min(levels[weights > 1e-14]) / edge_factor + 2e-6
    jc = root(lambda jj: inv_vertex(-edge_factor * jj, levels, weights) + const / jj, low_j, 0.4)
    f0 = inv_vertex(edge, levels, weights) + const / j
    answer = {"K_over_pi": k / math.pi, "threshold": edge, "J_at_first_resonance": jc,
              "threshold_inverse_T": float(f0), "minus_G_at_threshold": const / j}
    # Search below both the lowest bright pole and the free threshold.
    # As J varies the bare closed pole can move below the open edge.
    lower = max(0.0, edge - min(levels[weights > 1e-14]) + 1e-10)
    def denom(binding):
        return inv_vertex(edge - binding, levels, weights) + laplace_integral(85, c, binding, j)
    if denom(lower) > 0:
        binding = root(denom, lower, 1)
        assert abs(inv_vertex(edge - binding, levels, weights)
                   + laplace_integral(135, c, binding, j)) < 8e-10
        answer["bright_binding"] = binding
    else:
        answer["bright_binding"] = None
    return answer


def bands(n, l, j):
    p = 2 * math.pi * np.arange(n) / n
    kpx = 2 * math.pi * l / n
    ex = -2 * j * (np.cos(p) + np.cos(kpx - p))
    ey = -4 * j * np.cos(p)
    raw = ex[:, None, None] + ey[None, :, None] + ey[None, None, :]
    # Independent check of the relative-ring twist, coordinate by coordinate.
    allowed = 2 * math.pi * (np.arange(n) - l / 2) / n
    assert max(abs(ex + 4 * j * math.cos(kpx / 2) * np.cos(allowed))) < 7e-15
    values, counts = np.unique(np.round(raw, 13), return_counts=True)
    assert sum(counts) == n ** 3
    return values, counts


def use_moments(bands, counts, levels, residues, h, beta_values):
    # A=(D I-H)/R is nonnegative as an operator and has norm <=1.
    bound = max(max(abs(bands)), float(np.max(np.sum(abs(h), axis=1))))
    # The open kinetic piece adds at most 1.2 to the free entrance row.
    assert bound + max(abs(bands)) < 4
    d, r, order = 4.0, 8.0, 850
    z_open, z_close = (d - bands) / r, (d - levels) / r
    w_open = counts / sum(counts)
    open_power = np.ones_like(bands)
    closed_power = np.ones_like(levels)
    om, cm = [], []
    for _ in range(order - 1):
        om.append(float(np.sum(w_open * open_power)))
        cm.append(float(np.sum(residues * closed_power)))
        open_power *= z_open
        closed_power *= z_close
    p = np.zeros(order + 1)
    p[2:] = np.convolve(om, cm)[:order - 1] / r ** 2
    dm = np.zeros_like(p)
    for k in range(2, order + 1):
        dm[k] = k * p[k] + np.dot(p[1:k], dm[k - 1:0:-1])
    assert np.all(dm >= 0)
    results = {}
    for beta in beta_values:
        factor = math.exp(-beta * d)
        z0 = float(counts @ np.exp(-beta * bands) + np.sum(np.exp(-beta * levels)))
        dz = 0
        for k in range(1, order + 1):
            factor *= (beta * r) / k
            dz += factor * dm[k]
        # n0, n1 terms are identical; positivity avoids subtraction.
        log_rem = (math.log(2 * (int(sum(counts)) + len(levels))) - beta * d
                   + (order + 1) * math.log(beta * r) - math.lgamma(order + 2)
                   - math.log1p(-beta * r / (order + 2)))
        rem = math.exp(max(log_rem, -700))
        assert rem < 2e-25
        results[str(beta)] = {"dZ": dz, "Z0": z0, "conditional_F_at_on_minus_off": -math.log1p(dz / z0) / beta,
                              "fractional_heat_weight_excess": dz / z0, "absolute_series_tail_bound": rem}
    return results


def check_contour(bands, counts, levels, residues, lower, beta_values, npoints):
    # Trace of resolvent difference is d/dz log[1-g(z)u(z)].
    left, right = lower - 0.09, 4.1
    span = (right - left) / 2
    center = (right + left) / 2
    w = counts / sum(counts)
    beta = np.asarray(beta_values)
    sums = np.zeros(len(beta))
    for k in range(npoints):
        theta = 2 * math.pi * (k + 0.5) / npoints
        z = center + span * math.cos(theta) + 0.48j * math.sin(theta)
        dz = -span * math.sin(theta) + 0.48j * math.cos(theta)
        ro, rc = 1 / (z - bands), 1 / (z - levels)
        g, u = np.sum(w * ro), np.sum(residues * rc)
        dg, du = -np.sum(w * ro ** 2), -np.sum(residues * rc ** 2)
        trace = -(dg * u + g * du) / (1 - g * u)
        sums += (np.exp(-beta * (z - lower)) * dz * trace / 1j).real
    return sums * np.exp(-beta * lower) / npoints


def finite(n, l, j, levels, residues, h):
    ev, mult = bands(n, l, j)
    k = 2 * math.pi * l / n
    e0 = min(ev)
    edge = -4 * j * (2 + math.cos(k / 2))
    def den(binding):
        f = inv_vertex(e0 - binding, levels, residues)
        return f + np.sum((mult / n ** 3) / ((ev - e0) + binding))
    upper = 1
    lower = max(1e-11, e0 - min(levels[residues > 1e-14]) + 1e-11)
    binding = root(den, lower, upper)
    energy = e0 - binding
    # Once the entrance is eliminated both the open plane waves and the
    # internal partners enter the residue normalization.
    visible = residues > 1e-14
    uinv = inv_vertex(energy, levels, residues)
    internal_term = uinv ** 2 * np.sum(residues[visible] / (energy - levels[visible]) ** 2)
    all_norm = internal_term + np.sum((mult / n ** 3) / (energy - ev) ** 2)
    single_threshold_line = 1 / (n ** 3 * binding ** 2 * all_norm)
    assert 0 < single_threshold_line * mult[0] < 1
    beta_values = [4, 10, 40]
    thermal = use_moments(ev, mult, levels, residues, h, beta_values)
    lower = min(e0 - binding, min(levels))
    for npts in (256, 512):
        contour = check_contour(ev, mult, levels, residues, lower, beta_values, npts)
        for beta, dz in zip(beta_values, contour):
            row = thermal[str(beta)]
            err = abs(dz / row["dZ"] - 1)
            assert err < 2e-8, (npts, beta, err)
            if npts == 512:
                row["contour_relative_discrepancy"] = err
    return {"n": n, "K_index": l, "K_over_pi": 2 * l / n,
            "edge_discrete_minus_bulk": e0 - edge, "free_lowest_degeneracy": int(mult[0]),
            "pair_line": e0 - binding, "binding_from_free_box_min": binding,
            "overlap_probability_single_physical_threshold_pair": single_threshold_line,
            "overlap_probability_bright_sum_of_threshold_pairs": single_threshold_line * mult[0],
            "binding_from_bulk_edge": edge - e0 + binding, "heat": thermal}


def compute():
    lev, wts, h = make_station()
    j, k = 0.1, 3 * math.pi / 5
    rows = [finite(50, 0, j, lev, wts, h), finite(50, 15, j, lev, wts, h), finite(25, 7, j, lev, wts, h)]
    base = bulk(0, j, lev, wts)["J_at_first_resonance"]
    slope = {}
    for small in (0.04, 0.02):
        shifted = bulk(small, j, lev, wts)["J_at_first_resonance"]
        slope[str(small)] = (shifted / base - 1) / small ** 2
        assert abs(slope[str(small)] - 1 / 24) < 4e-6
    return {"bulk": [bulk(v, j, lev, wts) for v in (0, k, 14 * math.pi / 25)],
            "fractional_small_K_squared_coefficient": slope,
            "alternative_closed_pair_hopping_0.15": bulk(k, j, lev, wts, 0.15),
            "finite": rows, "thermal_work_difference_K_minus_zero":
                {b: rows[1]["heat"][b]["conditional_F_at_on_minus_off"] - rows[0]["heat"][b]["conditional_F_at_on_minus_off"] for b in ("4", "10", "40")}}


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            compare(x, y)
    elif a is None:
        assert b is None
    else:
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=2e-12), (a, b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = HERE / "independent_results.json"
    actual = compute()
    if args.check:
        compare(actual, json.loads(output.read_bytes()))
        print("2944 independent threshold, twisted box and finite thermal work verified")
    elif args.write:
        output.write_text(json.dumps(actual, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        parser.error("choose --check or --write")

