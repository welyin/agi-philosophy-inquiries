"""Audit two phase-return ports using the full four-dimensional state."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1.0, -1.0])


def thermal(p):
    return np.diag([1 - p, p])


def block(matrix):
    out = np.zeros((4, 4), dtype=complex)
    out[1:3, 1:3] = matrix
    return out


def source(axis, q, r):
    # Physical half exchange first, then rotate the internal axes of the source.
    base = np.kron(thermal(q + r), thermal(q - r)).astype(complex)
    target_bloch = X if axis == 0 else Y
    eigenvalues, eigenvectors = np.linalg.eigh(target_bloch)
    assert np.allclose(eigenvalues, [-1, 1])
    unitary = np.eye(4, dtype=complex)
    unitary[1:3, 1:3] = eigenvectors
    return unitary @ base @ unitary.conj().T


def average_over_continuous_wait(rho, hamiltonian):
    # Exact integral at T=hbar=1, using eigenfrequencies of the actual matrix.
    energy, basis = np.linalg.eigh(hamiltonian)
    gaps = energy[:, None] - energy[None, :]
    kernel = np.exp(-0.5j * gaps) * np.sinc(gaps / (2 * np.pi))
    return basis @ (kernel * (basis.conj().T @ rho @ basis)) @ basis.conj().T


def measured_loss(field, q, r):
    h = block(field[0] * X + field[1] * Y + field[2] * Z)
    # Distinct spectator energies have no leverage on the postselected port.
    h += np.diag([-0.7, 0.6, 0.6, 1.9])
    total_loss = 0.0
    for axis, observable in enumerate([X, Y]):
        rho = source(axis, q, r)
        meter = block(observable)
        assert abs(np.trace(meter @ rho).real - 2 * r) < 1e-12
        out = average_over_continuous_wait(rho, h)
        total_loss += (2 * r - np.trace(meter @ out).real) / (4 * r)
    return total_loss


def first_positive_sidelobe():
    low, high = 2 * math.pi, 2.5 * math.pi
    for _ in range(52):
        middle = (low + high) / 2
        if middle * math.cos(middle) - math.sin(middle) > 0:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def evaluate():
    directions = [np.array(v, float) / np.linalg.norm(v) for v in
                  [(1, 0, 0), (0, 0, 1), (1, 2, -4), (-5, 1, 7)]]
    cases = 0
    for q, r in [(0.3, 0.16), (0.19, 0.02)]:
        for s in (0, 0.031, 1.17, 2.4, 3.8626259, 9.33, 103.7):
            for n in directions:
                w = measured_loss(s * n, q, r)
                prediction = (1 + n[2] ** 2) * (1 - np.sinc(2 * s / np.pi)) / 2
                assert abs(w - prediction) < 1e-12
                cases += 1
    peak = first_positive_sidelobe()
    minimum = (1 - 1 / math.sqrt(1 + peak ** 2)) / 2
    assert abs(measured_loss(peak / 2 * directions[0], 0.3, 0.16) - minimum) < 1e-13
    m = 64
    times = (np.arange(m) + 0.5) / m
    s = 2 * np.pi * m
    errors = np.sin(s * times) ** 2
    assert errors.max() < 1e-23
    continuous = measured_loss(s * directions[0], 0.3, 0.16)
    assert abs(continuous - 0.5) < 1e-12
    return {"round": 2732, "direct_matrix_cases": cases,
            "sidelobe_root_in_2pi_to_5pi_over_2": round(peak, 10),
            "sharp_loss_floor_for_s_at_least_pi_over_2": round(minimum, 10),
            "midpoint_wait_bins": m, "uniform_cdf_distance": 1 / (2 * m),
            "midpoint_alias_s_over_pi": 2 * m,
            "two_port_grid_alias_loss": 0, "true_uniform_loss_at_alias": round(continuous, 10),
            "registered_global_norm_base_energy_is_irrelevant_in_single_sector": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    flags = parser.parse_args()
    raw = (json.dumps(evaluate(), indent=2) + "\n").encode()
    path = HERE / "independent_results.json"
    if flags.check:
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
    print("2732 independent verified", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
