"""Certify two bound-state clock lines by Cartesian Rayleigh--Ritz and residual estimates."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
BASIS_FREQUENCY = 1.25
OMEGAS = (1., 1.5)
LIMIT = 10
CARRIER_OFFSET = 1.25


def enumerated_basis():
    return sorted((n for n in product(range(LIMIT + 3), repeat=3)
                   if sum(n) <= LIMIT + 2 and sum(n) % 2 == 0), key=lambda n: (sum(n), n))


def step(key, axis):
    n = key[axis]
    for delta, factor in ((1, np.sqrt(n + 1)), (-1, np.sqrt(n))):
        if factor:
            changed = list(key)
            changed[axis] += delta
            yield tuple(changed), factor


def ground(omega, e):
    basis = enumerated_basis()
    index = {occupation: i for i, occupation in enumerate(basis)}
    n = sum(sum(key) <= LIMIT for key in basis)
    nu = BASIS_FREQUENCY
    potential = (e + (omega**2 - nu**2) * np.eye(3)) / (4 * nu)
    full_action = np.zeros((len(basis), n))
    for col, key in enumerate(basis[:n]):
        full_action[col, col] = nu * (sum(key) + 1.5)
        for j in range(3):
            for middle, scale1 in step(key, j):
                for i in range(3):
                    for end, scale2 in step(middle, i):
                        full_action[index[end], col] += potential[i, j] * scale1 * scale2
    h = full_action[:n]
    assert np.max(np.abs(h - h.T)) < 1e-14
    roots, vecs = np.linalg.eigh(h)
    ritz = roots[0]
    v = vecs[:, 0]
    residual_squared = np.linalg.norm(full_action @ v - np.pad(ritz * v, (0, len(basis)-n)))**2
    # Every true first excitation is above the isotropic lower-comparison oscillator's.
    floor = 2.5 * np.sqrt(omega**2 - np.linalg.norm(e, 2))
    assert floor > ritz
    energy_error = residual_squared / (floor - ritz)
    vector_error = np.sqrt(2 * residual_squared) / (floor - ritz)
    return ritz, v, energy_error, vector_error


def bisquared_form(omega, e):
    # Matrix elements of dH off the vacuum in the flat physical oscillator basis.
    amplitudes = [np.sqrt(2.) * e[i, i] / (4 * omega) for i in range(3)]
    amplitudes += [e[i, j] / (2 * omega) for i in range(3) for j in range(i)]
    return -np.dot(amplitudes, amplitudes) / (2 * omega)


def spectrum(e):
    a, b = (ground(omega, e) for omega in OMEGAS)
    gap = CARRIER_OFFSET + b[0] - a[0]
    tolerance = a[2] + b[2] + 6e-14
    fc = abs(np.vdot(a[1], b[1]))**2
    fc_tolerance = 2 * (a[3] + b[3]) + 7e-14
    eigs = np.linalg.eigvalsh(e)
    w0, w1 = (np.sqrt(omega**2 + eigs) for omega in OMEGAS)
    exact_gap = CARRIER_OFFSET + sum(w1 - w0) / 2
    exact_fc = np.prod(2 * np.sqrt(w1 * w0) / (w1 + w0))
    assert abs(gap - exact_gap) <= tolerance and abs(fc - exact_fc) <= fc_tolerance
    perturbed = bisquared_form(OMEGAS[1], e) - bisquared_form(OMEGAS[0], e)
    return {"ritz_frequency": float(gap), "energy_error_bound": float(tolerance),
            "projected_line_weight": float(fc), "weight_error_bound": float(fc_tolerance),
            "flat_virtual_transitions_quadratic_shift": float(perturbed)}


def run():
    c, s = np.cos(np.pi/6), np.sin(np.pi/6)
    zrot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    heldout = zrot @ np.diag([-.06, -.02, .08]) @ zrot.T
    e2 = np.sum(heldout**2)
    flat = spectrum(np.zeros((3, 3)))
    first = spectrum(np.diag([-.08, .04, .04]))
    test = spectrum(heldout)
    reversed_field = spectrum(-heldout)
    coeff = test["flat_virtual_transitions_quadratic_shift"] / e2
    assert abs(coeff - (1 - 1 / 1.5**3) / 16) < 3e-16
    for values in (flat, first, test, reversed_field):
        assert values["energy_error_bound"] < 7e-8 and values["weight_error_bound"] < .002
    # Contact energy shifts a line while keeping spring force, mass and flat spectra.
    extra = .012 * e2
    assert extra > 30 * test["energy_error_bound"]
    return {"basis_total_quanta": LIMIT, "flat": flat, "A": first, "B": test,
            "opposite_B": reversed_field, "energy_shift_per_trace_E2": float(coeff),
            "extra_contact_gap_at_B_c_0p012": float(extra)}


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    else:
        np.testing.assert_allclose(a, b, rtol=1e-7, atol=2e-14)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    checked = parser.parse_args().check
    values = run()
    path = HERE / "independent_results.json"
    if checked:
        compare(values, json.loads(path.read_text(encoding="utf8")))
    else:
        path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
