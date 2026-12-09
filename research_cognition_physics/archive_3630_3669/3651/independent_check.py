"""Real bonds, tagged standing waves and a fixed-population pump contact readout."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
LENGTH = 48
THETA = 0.06346488749200994
MASS = [0.41553203, 1.08787697]


def density_laplacian(density):
    return np.roll(density, 1) + np.roll(density, -1) - 2*density


def check_axis(m, index):
    x = np.arange(LENGTH)
    p = 2*math.pi*index/LENGTH
    wave = np.cos(2*p*x)
    stagger = (-1.0)**x
    e = np.eye(LENGTH)
    hop = np.zeros_like(e, dtype=complex)
    for distance, strength in ((1, math.cos(THETA)), (3, -math.sin(THETA))):
        shift = np.roll(e, -distance, axis=0)
        hop += -1j*strength*(shift-shift.T)
    h0 = hop + m*np.diag(stagger)
    branches = []
    for direction in (1, -1):
        plane = np.exp(1j*direction*p*x) / math.sqrt(LENGTH)
        basis = np.column_stack([plane, stagger*plane])
        vals, vec = np.linalg.eigh(basis.conj().T @ h0 @ basis)
        spinor = basis @ vec[:, -1]
        spinor *= np.exp(-1j*np.angle(np.vdot(plane, spinor)))
        assert np.linalg.norm(h0 @ spinor - vals[-1]*spinor) < 1e-12
        branches.append(spinor)
    energy = float(vals[-1])
    matter = [(branches[0] + sign*branches[1])/math.sqrt(2) for sign in (1, -1)]
    densities = [abs(psi)**2 for psi in matter]
    density_contrast = float(wave @ (densities[0]-densities[1]))
    assert abs(density_contrast - m/energy) < 3e-13
    rows = []
    for strength in (0.0, 2.0):
        def difference(s):
            # Fixed-total pump rotation acts on the uniform and normalized cosine orbitals.
            site = math.cos(s/math.sqrt(2)) + math.sqrt(2)*math.sin(s/math.sqrt(2))*wave
            assert abs(np.mean(site**2) - 1) < 5e-15
            h = site[:, None]*hop*site[None, :] + np.diag(
                m*stagger*site + strength*density_laplacian(site**2)/4)
            return float(np.vdot(matter[0], h @ matter[0]).real -
                         np.vdot(matter[1], h @ matter[1]).real)
        shifts = []
        for ds in (1e-3, 1e-4):
            shifts.append(-(difference(ds)-difference(-ds))/(2*ds))
        target = -m - strength*(math.cos(2*p)-1)*m/energy
        assert abs(shifts[1]-target) < 1e-8
        rows.append({"contact": strength, "force_contrast_symmetric_difference": shifts,
                     "force_contrast_continuous": target})
    return {"p_over_pi": 2*index/LENGTH, "mass": m, "energy": energy,
            "registered_density_contrast": density_contrast, "cases": rows}


def pump_phase_grating(index, density_contrast):
    # Freeze the carrier and its original gates, retain the installed number contacts.
    sites = (LENGTH, 4, 4)
    volume = math.prod(sites)
    n0 = 8
    total = n0*volume
    strength = 2.0
    delta = np.zeros(sites)
    delta[0, 0, 0] = 1
    stencil = -6*delta
    for axis in range(3):
        stencil += np.roll(delta, 1, axis=axis) + np.roll(delta, -1, axis=axis)
    v = strength*stencil/(4*n0)
    q = 4*math.pi*index/LENGTH
    cwave = np.cos(q*np.arange(LENGTH))[:, None, None]
    def contrast(t):
        occupied = np.exp(-1j*t*v)
        a0 = np.mean(occupied)
        ac = math.sqrt(2)*np.mean(cwave*occupied)
        # A translated site mask gives the cosine factor cos(q*x_carrier).
        return float(math.sqrt(2)*total*(a0.conjugate()*ac).imag*density_contrast)
    slope = -strength*(math.cos(q)-1)*density_contrast
    assert abs(contrast(1e-4)/1e-4-slope) < 1e-8
    return {"shape": list(sites), "total_bosons": total, "n0": n0,
            "contact": strength, "hold": 3.0,
            "imbalance_generator_contrast_after_hold": contrast(3.0),
            "initial_rate_contact_only": slope}


def produce():
    records = [check_axis(m, j) for m in MASS for j in (1, 4, 8)]
    for row in records:
        if math.isclose(row["p_over_pi"], 1/3):
            row["contact_only_finite_pump"] = pump_phase_grating(8, row["registered_density_contrast"])
            assert row["cases"][0]["force_contrast_continuous"] < 0 < row["cases"][1]["force_contrast_continuous"]
    return {"axial_length": LENGTH, "theta": THETA, "records": records}


def equal(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(equal(v, w) for v, w in zip(a, b))
    return math.isclose(a, b, rel_tol=1e-8, abs_tol=3e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    observed = produce()
    archive = HERE/"independent_results.json"
    if options.check:
        assert equal(observed, json.loads(archive.read_text(encoding="utf-8")))
        print("3651 independent OK")
    else:
        archive.write_text(json.dumps(observed, indent=2) + "\n", encoding="utf-8")
