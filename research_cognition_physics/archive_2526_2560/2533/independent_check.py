"""Independent test using the symmetric two-spin basis for the spin-one clock."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
Y = np.array([[0., -1.j], [1.j, 0.]])
Z = np.diag([1., -1.])
CLOCK_Y = (np.kron(Y, I) + np.kron(I, Y)) / 2
CLOCK_PARITY = np.kron(X, X)


def real_number(a):
    return round(float(np.real(a)), 10)


def clock_state(phi):
    half = np.array([np.exp(-0.5j * phi), np.exp(0.5j * phi)]) / np.sqrt(2)
    return np.kron(half, half)


def make_state(phi, visibility):
    left, right = clock_state(phi), clock_state(-phi)
    lvec = np.kron([1, 0], left)
    rvec = np.kron([0, 1], right)
    cross = np.outer(lvec, rvec.conj())
    return (np.outer(lvec, lvec.conj()) + np.outer(rvec, rvec.conj())
            + visibility * (cross + cross.conj().T)) / 2


def report():
    rows = []
    for phi in (0., np.pi/6, np.pi/3, np.pi/2):
        for v in (0., 0.75, 1.):
            rho = make_state(phi, v)
            angle = np.arctan2(np.sin(phi), v)
            a_plus = np.cos(angle) * X + np.sin(angle) * Z
            a_minus = np.cos(angle) * X - np.sin(angle) * Z
            bell = np.kron(a_plus + a_minus, CLOCK_PARITY) + np.kron(a_plus - a_minus, CLOCK_Y)
            value = np.trace(rho @ bell).real
            predicted = 2 * np.hypot(v, np.sin(phi))
            assert abs(value - predicted) < 1.e-12
            path_visibility = np.trace(rho @ np.kron(X, np.eye(4))).real
            assert abs(path_visibility - v * np.cos(phi) ** 2) < 1.e-12
            histogram = []
            vals, vec = np.linalg.eigh(CLOCK_Y)
            for path in (0, 1):
                block = rho[4*path:4*path+4, 4*path:4*path+4]
                probs = (np.diag(vec.conj().T @ block @ vec)).real * 2
                histogram.append([real_number(np.sum(probs[np.isclose(vals, m)])) for m in (-1, 0, 1)])
            rows.append({"phase_rad": real_number(phi), "mechanical_path_overlap": v,
                         "conditional_heat_by_path": histogram, "fringe": real_number(path_visibility),
                         "two_setting_correlator": real_number(value)})
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    data = (json.dumps(report(), indent=2) + "\n").encode()
    path = HERE / "independent_results.json"
    if cli.parse_args().check:
        assert path.read_bytes() == data
        print("2533 independent", hashlib.sha256(data).hexdigest()[:12])
    else:
        path.write_bytes(data)
