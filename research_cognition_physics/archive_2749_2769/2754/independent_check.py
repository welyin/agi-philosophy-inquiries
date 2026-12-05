"""Independent audit with timed field quadratures and physical pulse matrices."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def close(left, right):
    np.testing.assert_allclose(left, right, rtol=2e-11, atol=2e-11)


def reference(size, phase, upper_guard=False):
    real = np.sqrt(2 / (size + 1)) * np.sin(
        np.pi * np.arange(1, size + 1) / (size + 1)
    )
    ket = np.zeros(size + 1 + int(upper_guard), dtype=complex)
    ket[1:size + 1] = real * np.exp(1j * phase * np.arange(1, size + 1))
    return ket


def time_integral(width, center, dimension=9):
    points, weights = np.polynomial.legendre.leggauss(40)
    lower = np.diag(np.sqrt(np.arange(1, dimension)), 1)
    moment = np.zeros_like(lower, dtype=complex)
    for point, weight in zip(points, weights):
        time = center + point * width / 2
        quad = np.exp(-1j * time) * lower + np.exp(1j * time) * lower.T
        moment += weight * (quad @ quad - np.eye(dimension)) / 2
    selected = moment[np.ix_([0, 2], [0, 2])]
    w2 = np.exp(-2j * center) * np.sinc(width / np.pi)
    close(selected, [[0, np.sqrt(2) * w2], [np.sqrt(2) * w2.conjugate(), 4]])
    return selected, w2


def conserving_pulse(length, cols):
    """Basis (0 or 2 signal photons, pump level j)."""
    operation = np.eye(2 * length, dtype=complex)
    for j in range(1, length):
        slot = [j, length + j - 1]
        operation[np.ix_(slot, slot)] = cols
    counts = np.r_[2 * np.arange(length), 2 + 2 * np.arange(length)]
    close(counts[:, None] * operation, operation * counts[None, :])
    close(operation.conj().T @ operation, np.eye(2 * length))
    return operation


def detector(rho, reader, phase):
    exp_phase = np.exp(1j * phase)
    cols = np.array([[1, -1j * exp_phase], [-1j * exp_phase.conjugate(), 1]])
    operation = conserving_pulse(reader.size, cols / np.sqrt(2))
    joint = np.kron(rho, np.outer(reader, reader.conj()))
    out = operation @ joint @ operation.conj().T
    return float(np.trace(out[:reader.size, :reader.size]).real)


def phase_pair(rho, reader, angle):
    return (detector(rho, reader, angle) - detector(rho, reader, angle + np.pi)) / 2


def record(x):
    return round(float(x), 11)


def run():
    field, fourier = time_integral(np.pi / 3, 0.31)
    average, _ = time_integral(np.pi, 0.31)
    rows = []
    for size in [1, 2, 4, 7]:
        r = reference(size, 0.47)
        shifted = np.r_[r[1:], 0j]
        nu = np.vdot(r, shifted)
        close(abs(nu), np.cos(np.pi / (size + 1)))
        # Numerical radius via all phase-rotated Hermitian compressions.
        trunc_shift = np.diag(np.ones(size - 1), 1)
        for theta in np.arange(0.0, 6.28, 0.31):
            rotated = np.exp(1j * theta) * trunc_shift
            close(np.linalg.eigvalsh((rotated + rotated.conj().T) / 2)[-1], abs(nu))

        isometry = np.zeros((2 * r.size, 2), dtype=complex)
        isometry[:r.size, 0] = r
        isometry[r.size:, 1] = shifted
        compression = isometry.conj().T @ np.kron(field, np.eye(r.size)) @ isometry
        eig, states = np.linalg.eigh(compression)
        expected = 2 - np.sqrt(4 + 2 * abs(fourier * nu) ** 2)
        close(eig[0], expected)
        rho_out = []
        pump_pop = []
        source_flux = []
        for sign in [1, -1]:
            s0, s1 = states[:, 0] * [1, sign]
            columns = np.array([[s0, -s1.conjugate()], [s1, s0.conjugate()]])
            source = conserving_pulse(r.size, columns)
            joint = source @ np.r_[r, np.zeros_like(r)]
            bipartite = joint.reshape(2, r.size)
            rho = bipartite @ bipartite.conj().T
            rho_out.append(rho)
            pump_pop.append(np.sum(abs(bipartite) ** 2, axis=0))
            source_flux.append((np.trace(field @ rho)).real)
            close(np.trace(average @ rho), 4 * rho[1, 1])
            close(np.trace(field @ np.diag(np.diag(rho))), 4 * rho[1, 1])
            reader = reference(3, -0.63, upper_guard=True)
            link = np.sum(reader[1:] * reader[:-1].conj())
            z = (phase_pair(rho, reader, np.pi / 2) -
                 1j * phase_pair(rho, reader, 0)) / link
            close(z, rho[0, 1])
            close(source_flux[-1], 4 * rho[1, 1] + 2 * np.sqrt(2) *
                  (fourier * z.conjugate()).real)
            numbered = np.eye(reader.size, dtype=complex)[2]
            close(phase_pair(rho, numbered, 0), 0)
            close(phase_pair(rho, numbered, np.pi / 2), 0)
        close(np.diag(rho_out[0]), np.diag(rho_out[1]))
        close(pump_pop[0], pump_pop[1])
        close(rho_out[0][0, 1], -rho_out[1][0, 1])
        close(source_flux[0], expected)
        assert source_flux[1] >= -1e-12
        rows.append({"levels_occupied": size, "visibility": record(abs(nu)),
                     "stress_plus": record(source_flux[0]), "stress_minus": record(source_flux[1]),
                     "signal_number": record(2 * rho_out[0][1, 1].real)})
    return {"checks": "PASS", "normalized_window_width": "pi/3",
            "window_center": 0.31, "rows": rows,
            "unrestricted_oscillator_lower_bound": record(np.sqrt(1 - abs(fourier)**2) - 1)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(run(), ensure_ascii=False, indent=2) + "\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert data == path.read_bytes()
    else:
        with path.open("xb") as output:
            output.write(data)
    print(hashlib.sha256(data).hexdigest()[:12])
