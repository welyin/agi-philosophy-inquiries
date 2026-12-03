"""Masked Maxwell energy, closed-cavity support stress and the finite-window recoil."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def integrate_mode(r, m, n, nodes=36):
    q, weights = np.polynomial.legendre.leggauss(nodes)
    s, w = (1 + q) / 2, weights / 2
    mask = np.sin(np.pi * s) ** 2
    def axis(order):
        u = np.sin(order*np.pi*s) ** 2
        return np.dot(w*mask, u), np.dot(w*mask, 1-u)
    sx, cx = axis(m)
    sy, cy = axis(n)
    kx2, ky2 = m*m/r, n*n*r
    fx = kx2/(kx2 + ky2)
    fy = 1 - fx
    electromagnetic_energy = 2*np.dot(w, mask)*(sx*sy + fx*cx*sy + fy*sx*cy)
    return math.sqrt((kx2 + ky2)/5), float(electromagnetic_energy), fx, fy


def cavity(r, upper):
    weights = [1-upper, upper]
    energy = masked = 0.
    support = np.zeros(3)
    for p, (m,n) in zip(weights, [(2,1), (1,2)]):
        e, weighted, fx, fy = integrate_mode(r, m, n)
        expected = 1/8 + (fx if m == 2 else fy)/16
        assert np.isclose(weighted, expected, atol=4e-15, rtol=0)
        energy += p*e
        masked += p*e*weighted
        support -= p*e*np.array([fx, fy, 0.])
        # Independent wall-force check via finite differences of the mode spectrum.
        lx, ly = math.sqrt(r), 1/math.sqrt(r)
        mode = lambda x, y: math.sqrt((m/x)**2 + (n/y)**2)/math.sqrt(5)
        h = 1e-5
        force_x = -(mode(lx*(1+h), ly) - mode(lx*(1-h), ly))/(2*h)
        force_y = -(mode(lx, ly*(1+h)) - mode(lx, ly*(1-h)))/(2*h)
        assert np.allclose([force_x, force_y], [e*fx, e*fy], rtol=2e-9, atol=1e-10)
    assert np.isclose(sum(support), -energy)
    return {key: round(value, 11) for key, value in {
        "field_energy":energy, "masked_field_energy":masked, "masked_total_trace_ideal":0.,
        "needed_integrated_support_xx":support[0], "needed_integrated_support_yy":support[1],
        "needed_integrated_support_zz":support[2]}.items()}


def recoil(r):
    eps_out = r / (1+2*r)
    mirror_e, mirror_p = 1 + r - eps_out, r+eps_out
    assert math.isclose(mirror_e**2 - mirror_p**2, 1)
    velocity = mirror_p / mirror_e
    def moment(t):
        if t < 0:
            return r*t*t
        return eps_out*t*t + mirror_e*(velocity*t)**2
    def trace(t):
        h = .2
        virial = (moment(t+h) + moment(t-h) - 2*moment(t)) / h**2
        return (1+r) - virial/2
    before, after = trace(-1), trace(1)
    assert np.allclose([before, after], [1., 1/mirror_e])
    return {"before_trace": round(before, 10), "after_trace":round(after,10),
            "whole_energy_before_and_after":1+r}


def run():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    square, sheared = [cavity(r,p) for r,p in cfg["aspect_and_upper_population"]]
    assert math.isclose(square["masked_field_energy"], 7/40)
    return {"square":square, "fixed_area_sheared":sheared,
            "recoil_in_clock_mass_units":recoil(cfg["free_recoil_energy_over_rest_mass"]),
            "cavity_stress_quantity":"vacuum-subtracted photon excitation contribution; compensating static support"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run()
    out = HERE / "results.json"
    if args.check:
        assert data == json.loads(out.read_text(encoding="utf-8"))
    else:
        out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("2649 main", hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12])
