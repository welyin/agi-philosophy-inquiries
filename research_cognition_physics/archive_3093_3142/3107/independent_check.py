"""Complete-energy susceptibility of a half-filled number-conserving XX chain."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


OUT = Path(__file__).with_name("independent_results.json")


def moments(q, e0, t=1.0):
    s, c = math.sin(q/2), math.cos(q/2)
    first = (8*t*e0**2*s**2 + 32*t**3*c**2*s**4/3) / math.pi
    a = math.atanh(s)
    inverse = (e0**2*a + 4*t**2*c**2*(a-s)) / (2*math.pi*t*s)
    low, high = 4*t*s*c, 4*t*s
    assert low**2*inverse <= first <= high**2*inverse
    return first, inverse, low, high


def real_space(length, mode, e0):
    q = 2*math.pi*mode/length
    local = np.zeros((length, length, length))
    for x in range(length):
        local[x, x, x] = e0
        for y in ((x-1) % length, (x+1) % length):
            local[x, x, y] = local[x, y, x] = -0.5
    h = local.sum(axis=0)
    hq = np.einsum("x,xij->ij", np.exp(1j*q*np.arange(length)), local)
    energies, vectors = np.linalg.eigh(h)
    n = length//2
    occupied = vectors[:, :n]
    excitations = energies[n:, None] - energies[None, :n]
    weight = abs(vectors[:, n:].conj().T @ hq @ occupied)**2
    first = 2*float(np.sum(weight*excitations))/length
    inverse = 2*float(np.sum(weight/excitations))/length
    comm = h @ hq - hq @ h
    double = hq.conj().T @ comm - comm @ hq.conj().T
    trace = np.trace(occupied.conj().T @ double @ occupied)/length
    assert abs(trace - first) < 1e-12
    k = 2*math.pi*np.arange(length)/length
    occ = np.cos(k) > 0
    mask = occ & ~np.roll(occ, -mode)
    gap = 2*(np.cos(k[mask]) - np.cos(k[mask]+q))
    v = e0 - np.cos(k[mask]) - np.cos(k[mask]+q)
    assert abs(first - 2*np.sum(v*v*gap)/length) < 1e-12
    assert abs(inverse - 2*np.sum(v*v/gap)/length) < 1e-12
    return [round(first, 10), round(inverse, 10)]


def run():
    rows = {}
    nodes, weights = np.polynomial.legendre.leggauss(48)
    for e0 in (0., 2.):
        row = {}
        for q in (0.4, 0.2, 0.1):
            first, inverse, low, high = moments(q, e0)
            x = nodes*q/2
            v = e0 + 2*math.cos(q/2)*np.sin(x)
            gap = 4*math.sin(q/2)*np.cos(x)
            for exact, f in [(first, v*v*gap), (inverse, v*v/gap)]:
                assert abs(exact - q*np.dot(weights, f)/(2*math.pi)) < 1e-12
            row[str(q)] = {
                "double_commutator_per_site": round(first, 11),
                "positive_static_susceptibility": round(inverse, 11),
                "support_energy_over_q": [round(low/q, 8), round(high/q, 8)]}
        row["finite_N14_q4pi_over14_F_chi"] = real_space(14, 2, e0)
        rows[str(e0)] = row
    return {"hopping_and_lattice_spacing_and_hbar": 1, "per_particle_local_energy": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.check:
        if result != json.loads(OUT.read_text(encoding="utf-8")):
            raise SystemExit("3107 independent output mismatch")
        print("3107 independent checks passed")
    else:
        OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
