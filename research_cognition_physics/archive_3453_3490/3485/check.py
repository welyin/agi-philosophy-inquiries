"""Rewire a neutral band by one site and compare actual local energy loadings."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I2 = np.eye(2)
I4 = np.eye(4)
X = np.array([[0, 1], [1, 0]])
Z = np.diag([1, -1])
G = np.kron(I2, np.ones((2, 2)) / 2)


def response(cfg):
    base = json.loads((HERE / cfg["hopping"]).read_bytes())[-1]["root"]
    diag = json.loads((HERE / cfg["masses"]).read_bytes())["same_spectrum_thermal_stress"]
    masses = np.array(diag["original_masses"])[cfg["mass_indices"]]
    angle = base["angle"]
    a, b = 2 * np.cos(angle), -2 * np.sin(angle)

    def velocity_shape(k):
        return a * np.sin(k) + b * np.sin(3 * k)

    def slope(k):
        return a * np.cos(k) + 3 * b * np.cos(3 * k)

    def h0(k):
        return velocity_shape(k) * np.kron(X, I2) + np.kron(Z, np.diag(masses))

    def wiring(k):
        return I4 + np.expm1(-1j * k) * G

    def h(k):
        u = wiring(k)
        return u @ h0(k) @ u.conj().T

    def vertex(target, source, moved):
        if moved:
            return wiring(target) @ ((h0(target) + h0(source)) / 2) @ wiring(source).conj().T
        return (h(target) + h(source)) / 2

    def bracket(k, q, moved):
        plus = vertex(k + q, k, moved)
        minus = vertex(k, k - q, moved)
        return (plus.conj().T @ plus - minus @ minus.conj().T) / (2 * q)

    shape0 = slope(0)
    width = abs(masses[1] ** 2 - masses[0] ** 2) / 4
    states = [np.kron([1, 0], [1, sign * 1j]) / np.sqrt(2) for sign in (1, -1)]
    rows = []
    for k in cfg["momenta"]:
        band, basis = np.linalg.eigh(h(k))
        hsq = h(k) @ h(k)
        shift = -0.5j * (G @ hsq - hsq @ G)
        soft = velocity_shape(k) * slope(k)
        assert np.isclose(np.linalg.norm(shift, 2), width)
        assert np.max(abs(np.diag(basis.conj().T @ shift @ basis))) < 1e-12
        check = []
        for q in cfg["clock_wavenumbers"]:
            center, carried = (bracket(k, q, m) for m in (False, True))
            finite_shift = center - carried
            coherent = [float(np.vdot(wiring(k) @ v, finite_shift @ wiring(k) @ v).real) for v in states]
            diag_delta = np.max(abs(np.diag(basis.conj().T @ finite_shift @ basis)))
            assert np.ptp(np.linalg.eigvalsh(carried)) < 2e-11
            assert max(abs(np.linalg.eigvalsh(center)[[0, -1]] - (soft + np.array([-width, width])))) < 8 * q**2
            assert np.linalg.norm(finite_shift - shift, 2) < 2 * q**2
            if q == min(cfg["clock_wavenumbers"]):
                assert np.isclose(abs(coherent[0]), width, rtol=1e-4)
            check.append(dict(q=q, center_minmax=np.linalg.eigvalsh(center)[[0, -1]].tolist(),
                              carried=float(np.trace(carried).real / 4),
                              coherent_difference=coherent, largest_band_diagonal_difference=float(diag_delta)))
        rows.append(dict(k=k, spectrum=band.tolist(), slope_product=float(soft), translation_target=float(shape0**2*k),
                         mass_squared_residual=float(velocity_shape(k)**2 - shape0**2*k**2), finite=check))

    # Directly install both real clock profiles on a periodic lattice.
    size = cfg["ring_cells"]
    kgrid = 2 * np.pi * np.arange(size) / size
    q0 = 2 * np.pi / size
    waves = np.exp(1j * np.outer(np.arange(size), kgrid)) / np.sqrt(size)
    transform = np.kron(waves, I4)
    def install(blocks):
        matrix = np.zeros((4 * size, 4 * size), complex)
        for i, block in enumerate(blocks):
            matrix[4*i:4*i+4, 4*i:4*i+4] = block
        return transform @ matrix @ transform.conj().T

    H = install([h(k) for k in kgrid])
    H0 = install([h0(k) for k in kgrid])
    wire = install([wiring(k) for k in kgrid])
    assert np.linalg.norm(wire @ H0 @ wire.conj().T - H) < 1e-12
    shifts = []
    for moved in (False, True):
        loadings = []
        bare = H0 if moved else H
        for profile in (np.cos(kgrid), np.sin(kgrid)):
            f = np.kron(np.diag(profile), I4)
            load = (f @ bare + bare @ f) / 2
            loadings.append(wire @ load @ wire.conj().T if moved else load)
        F, S = loadings
        result = 1j * (F @ S - S @ F) / q0
        expected = install([bracket(k, q0, moved) for k in kgrid])
        err = np.linalg.norm(result - expected, 2)
        assert err < 2e-12
        shifts.append(float(err))
    return dict(angle=angle, neutral_masses=masses.tolist(), c_squared=float(shape0**2),
                predicted_coherent_half_width=float(width), rows=rows, ring_real_profile_errors=shifts)


def match(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(match(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(match(x, y) for x, y in zip(a, b))
    return bool(np.isclose(a, b, rtol=1e-7, atol=1e-10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = response(json.loads((HERE / "inputs.json").read_bytes()))
    outfile = HERE / "results.json"
    if args.check:
        assert match(result, json.loads(outfile.read_bytes()))
    else:
        with outfile.open("x", encoding="utf8") as dest:
            dest.write(json.dumps(result, indent=2) + "\n")
    print("neutral band, real clock loadings, coherent and diagonal checks passed")
