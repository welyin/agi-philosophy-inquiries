"""Signed finite angle work and dark-band transfer on two complete chains."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


OUT = Path(__file__).with_name("independent_results.json")
ALPHA = 5 * math.pi / 6
STEP = math.pi / 6


def chain(charge):
    n = abs(charge)
    middle = np.diag(np.full(n-1, 8.))
    for j in range(n - 2):
        middle[j, j+1] = middle[j+1, j] = 1
    inverse = np.linalg.inv(middle)
    effective = -inverse[0, -1]
    profile = np.r_[-inverse[:, -1], 1.]
    return effective, profile, (inverse[0, 0], inverse[-1, -1])


def zero(charge, theta, description):
    lam, profile, _ = description
    phase = np.exp(1j * charge * (ALPHA + theta))
    j = np.arange(1, len(profile) + 1)
    tail = ((phase-1) * profile
            * np.exp(-1j * np.sign(charge) * j * theta))
    raw = np.r_[-lam*phase, lam, 0., 0., tail]
    return raw / np.linalg.norm(raw)


def graph(charge, theta, description):
    n = abs(charge)
    _, _, (left, right) = description
    h = np.zeros((4+n, 4+n), complex)
    for a, b, v in ((2, 0, 1.), (2, 1, 1.), (3, 0, 1.),
                    (3, 1, np.exp(1j * charge * (ALPHA + theta)))):
        h[a, b], h[b, a] = v, np.conj(v)
    sites = [2] + list(range(4, 4+n))
    unit = np.exp(-1j*np.sign(charge)*theta)
    for a, b in zip(sites, sites[1:]):
        h[b, a], h[a, b] = unit, unit.conj()
    for j in sites[1:-1]:
        h[j, j] = 8.
    h[2, 2], h[-1, -1] = left, right
    return h


def read(charge, direction):
    desc = chain(charge)
    initial, final = zero(charge, 0., desc), zero(charge, direction*STEP, desc)
    h0, h1 = graph(charge, 0., desc), graph(charge, direction*STEP, desc)
    assert np.linalg.norm(h0 @ initial) < 1e-13
    assert np.linalg.norm(h1 @ final) < 1e-13
    evals, basis = np.linalg.eigh(h1)
    probs = abs(basis.conj().T @ initial)**2
    p0 = abs(final.conj() @ initial)**2
    assert abs(probs[np.argmin(abs(evals))]-p0) < 1e-12
    mean = float(evals @ probs)
    cov = float(((evals-mean)**2) @ probs)
    assert abs(np.vdot(initial, h1 @ initial)-mean) < 1e-13
    assert abs(np.linalg.norm(h1 @ initial)**2 - mean**2-cov) < 1e-13
    # Finite smooth angle packet supported inside [-eps,eps], normalized cosine.
    # Quadrature checks convergence independently of the center/holding cost bound.
    eps = .002
    estimates = []
    for nodes in [24, 48]:
        x, w = np.polynomial.legendre.leggauss(nodes)
        weighted = w * np.cos(math.pi*x/2)**2
        estimates.append(float(weighted @ np.array([
            abs(np.vdot(zero(charge, eps*u + direction*STEP, desc),
                        zero(charge, eps*u, desc)))**2 for u in x])))
    assert abs(estimates[0] - estimates[1]) < 2e-13
    return {"initial_leaf_probability": float(abs(initial[-1])**2),
            "final_dark_leaf_probability": float(abs(final[-1])**2),
            "conditional_dark_readout": float(p0),
            "finite_angle_packet_dark_readout": estimates[-1],
            "conditional_orbital_work_mean_t": mean,
            "conditional_orbital_work_variance_t2": cov,
            "positive_energy_probability": float(probs[evals > 1e-10].sum()),
            "negative_energy_probability": float(probs[evals < -1e-10].sum()),
            "spectrometer_gap_t": float(np.sort(abs(evals))[1])}


def calculate():
    cases = {str(q): {str(sign): read(q, sign) for sign in [-1, 1]} for q in [-2, 3]}
    # The chosen sign of the angular pulse puts opposite charge species at phi=0.
    assert cases["3"]["-1"]["conditional_dark_readout"] < .001
    assert cases["-2"]["1"]["conditional_dark_readout"] < .03
    assert cases["3"]["1"]["conditional_dark_readout"] > .90
    assert cases["-2"]["-1"]["conditional_dark_readout"] > .90
    blank = {str(s): math.cos(ALPHA)-math.cos(ALPHA+s*STEP) for s in [-1, 1]}
    assert abs(blank["1"] - blank["-1"] - .5) < 3e-15
    return {"delta_over_t": 8, "positive_rotation_rad": STEP,
            "unit_empty_field_cost_over_t": blank,
            "compact_packet_half_width_rad": .002,
            "minimal_envelope_kinetic_energy_over_ER": (math.pi/(2*.002))**2,
            "center_and_finite_packet": cases}


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, float):
        return 0. if abs(value) < 1e-14 else float(f"{value:.10g}")
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = rounded(calculate())
    if parser.parse_args().check:
        assert json.loads(OUT.read_text(encoding="utf-8")) == result
        print("3194 independent check passed")
    else:
        OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
