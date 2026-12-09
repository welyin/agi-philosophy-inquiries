"""Light-front QED at one loop: complete source, momentum-transfer ambiguities."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def transverse(k):
    k = np.asarray(k, dtype=float)
    result = np.ones_like(k)
    nz = k != 0
    result[nz] = 4 * np.arcsinh(k[nz] / 2) / (k[nz] * np.hypot(2, k[nz]))
    return result


def nodes(order, width=2):
    g, w = np.polynomial.legendre.leggauss(order)
    # Smooth logit quadrature resolves the photon endpoint x=1 even at Q/m=1e-5.
    start = np.arange(-40, 40, width)
    s = (start[:, None] + width * (1 + g) / 2).ravel()
    h = np.exp(s)
    x = h / (1 + h)
    weight = np.tile(w, len(start)) * width / 2 * h / (1 + h) ** 2
    return x, h, weight


def solve(order):
    x, odds, weight = nodes(order)
    scale = 1 / (math.pi * CFG["alpha_inverse_rubidium"])
    def forms(z):
        h = float(transverse(z))
        be = scale * h / 3
        bg = -scale * float(weight @ (x*x * transverse(z * odds)))
        return np.array((scale * h / 2, be, bg))

    ae, be0, bg0 = forms(0)
    assert abs(be0 + bg0) < 1e-16
    rows = []
    xi = CFG["diagnostic_photon_weight"]
    def contrast(z):
        _, be, bg = forms(z)
        return be + xi * bg

    for z in CFG["momentum_over_mass"]:
        f2, be, bg = forms(z)
        rows.append({"Q_over_mass": z, "F2": f2, "B_e": be, "B_photon": bg, "B_total": be + bg,
                     "null_photon_weight": -be/bg,
                     "rival_minus_universal": CFG["rival_strength"] * contrast(z),
                     "linear_soft_ratio": (be+bg) / (z * math.pi**2 * scale / 16) if z else None})
        if z:
            assert be + bg > 0
    roots = []
    for lo, hi in CFG["zero_brackets"]:
        left = contrast(lo)
        assert left * contrast(hi) < 0
        for _ in range(55):
            mid = (lo + hi) / 2
            if contrast(mid) * left > 0:
                lo = mid
            else:
                hi = mid
        roots.append((lo + hi) / 2)
    rows_at_roots = np.array([forms(z)[1:] for z in roots])
    normalized = rows_at_roots / np.linalg.norm(rows_at_roots, axis=1)[:, None]
    sv_two = np.linalg.svd(normalized, compute_uv=False)
    third = forms(0)[1:]
    sv_three = np.linalg.svd(np.vstack([normalized, third/np.linalg.norm(third)]), compute_uv=False)
    assert sv_two[-1] < 1e-12 and sv_three[-1] > .2
    # Separate radial-momentum integral after azimuthal averaging.
    # s=p^2 and ds/(1+s) use the same odds mapping, without Feynman parameters.
    _, odds, weight = nodes(order, width=.25)
    for k in [.125, 1.5, 6.]:
        angular = np.sqrt((1 + (np.sqrt(odds)-k)**2) * (1 + (np.sqrt(odds)+k)**2))
        raw = weight @ ((1 + odds) / angular)
        assert abs(raw - transverse(k)) < (2e-6 if order==10 else 5e-9)
    return {"rows": rows, "distinct_null_transfers": roots, "two_band_singular_values": sv_two.tolist(),
            "with_soft_band_singular_values": sv_three.tolist(),
            "magnetic_anomaly_one_loop_minus_trap": ae-CFG["trap_anomaly"],
            "fractional_one_loop_error": ae/CFG["trap_anomaly"]-1}


def check(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(check(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(check(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=3e-8, abs_tol=1e-14)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    path = HERE / "results.json"
    first, last = (solve(order) for order in CFG["quadrature_orders"])
    assert check(first, last)
    if ap.parse_args().check:
        assert check(last, json.loads(path.read_bytes()))
        print("3536 complete electron + photon stress, finite-band ambiguity verified")
    else:
        path.write_text(json.dumps(last, indent=2) + "\n", encoding="utf8")
