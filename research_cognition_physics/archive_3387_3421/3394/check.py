"""Ordered large-flavor magnetic pole using the exact integer-time free propagator."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))


def calculate(kappa, mesh, magnitude, diagonal):
    p = 2*np.pi*np.arange(mesh)/mesh
    x, y, z = np.meshgrid(p, p, p, indexing="ij", sparse=True)
    vector = (magnitude / math.sqrt(2),) * 2 if diagonal else (magnitude, 0.0)
    cx = 1 / (2*kappa)
    def matter(sign):
        return np.arccosh(cx - np.cos(x + sign*vector[0]/2)
                         - np.cos(y + sign*vector[1]/2) - np.cos(z))

    ep, em, center = matter(1), matter(-1), matter(0)
    weight = np.sin(z)**2 * np.sinh(ep+em)/(np.sinh(ep)*np.sinh(em))
    denom = 2*np.sinh((ep+em)/2)**2
    k0 = float(np.mean(np.sin(z)**2 * np.cosh(center)/np.sinh(center)**3 - weight/denom))
    assert k0 > 0
    mass = math.acosh(cx-3)
    lower, upper = 0.0, math.cosh(min(1.15*magnitude, 1.98*mass))-1
    def kernel(s):
        return k0 - s*np.mean(weight / (denom*(denom-s)))
    assert kernel(upper) < 0
    for _ in range(44):
        mid = (lower+upper)/2
        if kernel(mid) > 0:
            lower = mid
        else:
            upper = mid
    s = (lower+upper)/2
    root = 2 * math.asinh(math.sqrt(s / 2))
    spatial_hat2 = sum(4*math.sin(v/2)**2 for v in vector)
    amplitude = spatial_hat2 / (math.sinh(root)*float(np.mean(weight/(denom-s)**2)))
    return {"momentum": magnitude, "direction": "plane_diagonal" if diagonal else "axis",
            "static_kernel": k0, "pole_energy": root, "phase_speed": root/magnitude,
            "integer_time_magnetic_amplitude": amplitude,
            "pair_edge_lower_bound": 2*mass,
            "pair_edge_upper_bound": 2*math.acosh(cx-1-sum(math.cos(v/2) for v in vector))}


def results():
    grids = {}
    for mesh in CFG["spatial_quadratures"]:
        grids[str(mesh)] = [calculate(CFG["kappa"], mesh, q, diagonal)
                            for q in CFG["momenta"] for diagonal in (False, True)]
    small, large = (grids[str(mesh)] for mesh in CFG["spatial_quadratures"][-2:])
    convergence = {field: max(abs(a[field]-b[field]) for a, b in zip(small, large))
                   for field in ["pole_energy", "integer_time_magnetic_amplitude"]}
    return {"quadratures": grids, "last_grid_changes": convergence}


def match(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(match(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(match(a, b) for a, b in zip(x, y))
    if isinstance(x, str):
        return x == y
    return math.isclose(x, y, rel_tol=8e-10, abs_tol=1e-12)


if __name__ == "__main__":
    data = results()
    dest = HERE / "results.json"
    if "--check" in sys.argv:
        assert match(data, json.loads(dest.read_text(encoding="utf8")))
        print("Verified transverse gauge poles and integer-time amplitudes.")
    else:
        dest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
