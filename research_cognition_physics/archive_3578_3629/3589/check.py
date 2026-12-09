"""Three-dimensional oriented exchange, with real-space incidence phases."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def bond(length):
    return length * np.exp((1 - length**2) / 2)


def cross_matrix(x):
    a, b, c = x
    return np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])


def blocks(q, gamma, r):
    # Edges and faces are indexed by their lower vertex, prior to centering.
    b = gamma * np.expm1(1j * q)
    return b, r[:, None] * cross_matrix(b)


def spectrum(q, gamma, r, m, carrier):
    b, c = blocks(q, gamma, r)
    h = np.eye(7, dtype=complex) * carrier
    h[0, 0] += 2 * m
    h[1:4, 0] = b
    h[0, 1:4] = b.conj()
    h[4:, 1:4] = c
    h[1:4, 4:] = c.conj().T
    return h, np.linalg.eigvalsh(h)


def expected(q, gamma, r, m, carrier):
    b = 2 * gamma * np.sin(q / 2)
    sigma = np.linalg.norm(b)
    singular = np.linalg.svd(r[:, None] * cross_matrix(b), compute_uv=False)[:2]
    root = np.hypot(sigma, m)
    return np.sort(carrier + np.r_[m - root, m + root, singular, -singular, 0.])


def plane_readout(q, gamma, r, m, carrier, times):
    b = 2 * gamma * np.sin(q / 2)
    n = b / np.linalg.norm(b)
    u = np.array([1., 0., 0.]) - n * n[0]
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    h, energies = spectrum(q, gamma, r, m, carrier)
    evals, modes = np.linalg.eigh(h)
    initial = np.zeros((7, 2), dtype=complex)
    initial[1:4] = np.exp(1j * q / 2)[:, None] * np.column_stack((u, v))
    populations = []
    for t in times:
        state = modes @ (np.exp(-1j * t * evals)[:, None] * (modes.conj().T @ initial))
        assert np.max(np.abs(state[0])) < 1e-11
        populations.append(np.sum(np.abs(state[4:])**2, axis=0))
    return {"energies": energies, "face_probabilities_ordinary_extraordinary": populations}


def compact_loops(shape, gamma, r, times):
    axes = [2 * np.pi * np.fft.fftfreq(n) for n in shape]
    q = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    b = 2 * gamma * np.sin(q / 2)
    # C† applied to a single real face. The centering phase of each source
    # cancels from an occupation summed over all final face positions.
    sigma = np.linalg.norm(b, axis=-1)
    n = np.divide(b, sigma[..., None], out=np.zeros_like(b), where=sigma[..., None] > 0)
    ex = np.array([1., 0., 0.])
    u = ex - n[..., 0, None] * n
    unorm = np.linalg.norm(u, axis=-1)
    u = np.divide(u, unorm[..., None], out=np.zeros_like(u), where=unorm[..., None] > 0)
    u[unorm == 0] = [0., 1., 0.]
    v = np.cross(n, u)
    assert r[1] == r[2] == 1
    sigma_extra = sigma * np.sqrt(1 + (r[0]**2 - 1) * (1 - n[..., 0]**2))
    result = []
    for axis in np.eye(3):
        edge = np.cross(axis, b)
        ordinary = np.sum(edge * u, axis=-1)**2
        extra = np.sum(edge * v, axis=-1)**2
        norm = np.sum(edge**2)
        assert abs(np.sum(ordinary + extra) / norm - 1) < 1e-12
        result.append([np.sum(ordinary * np.sin(sigma * t)**2
                              + extra * np.sin(sigma_extra * t)**2) / norm for t in times])
    return result


def calculate(p):
    lengths = p["equilibrium_bond"] * np.array(p["axis_stretches"])
    gamma = bond(lengths)
    q = 2 * np.pi * np.array(p["held_out_winding"]) / p["box_cells"]
    matched = np.array(p["plane_weights_xyz_normals"])
    alternative = np.array(p["alternative_plane_weights_xyz_normals"])
    m, carrier = p["node_detuning_half"], p["carrier"]
    b = 2 * gamma * np.sin(q / 2)
    sigma = np.linalg.norm(b)
    half_times = np.pi * np.array([.5, 1.]) / sigma
    for phases in [q, np.zeros(3), np.array([np.pi, -.2, .37]), np.array([.6, 0., 0.])]:
        for r in [matched, alternative]:
            write, curl = blocks(phases, gamma, r)
            assert np.linalg.norm(curl @ write) < 1e-12
            for mass in [0., m]:
                numerical = spectrum(phases, gamma, r, mass, carrier)[1]
                assert np.max(np.abs(numerical - expected(phases, gamma, r, mass, carrier))) < 2e-12
            if np.all(r == 1):
                edge_square = np.outer(write, write.conj()) + curl.conj().T @ curl
                assert np.linalg.norm(edge_square - np.vdot(write, write) * np.eye(3)) < 3e-12
    force = -b[0]**2 * (1 - lengths[0]**2) / sigma
    forces = np.array([force, force * sigma / np.hypot(m, sigma)])
    step = p["force_difference_step"]
    signs = []
    for sign in [-1, 1]:
        ell = lengths * np.exp([sign * step, 0., 0.])
        d = np.linalg.norm(2 * bond(ell) * np.sin(q / 2))
        signs.append([d, m + np.hypot(m, d)])
    assert np.max(abs(forces + np.diff(signs, axis=0)[0] / (2 * step))) < 2e-9
    angle = np.deg2rad(p["equal_length_skew_degrees"])
    frame = np.diag(gamma * lengths)
    frame[1] = frame[1, 1] * np.array([np.sin(angle), np.cos(angle), 0.])
    return {
        "bond_lengths": lengths, "gamma": gamma, "q_cell": q, "centered_b": b,
        "sigma": sigma, "mass_splitting_centered_root": np.hypot(m, sigma),
        "long_wave_axis_speeds_rectangular": gamma * lengths,
        "skewed_long_wave_tensor": frame.T @ frame,
        "skewed_lab_x_phase_speed": np.linalg.norm(frame[:, 0]),
        "times_prepared_polarizations": half_times,
        "matched": plane_readout(q, gamma, matched, m, carrier, half_times),
        "yz_gain_changed": plane_readout(q, gamma, alternative, m, carrier, half_times),
        "closed_loop_face_probability_xyz_rows_matched": compact_loops(
            p["box_cells"], gamma, matched, p["loop_observation_times"]),
        "closed_loop_face_probability_xyz_rows_yz_gain_changed": compact_loops(
            p["box_cells"], gamma, alternative, p["loop_observation_times"]),
        "matched_force_transverse_upper_matter_upper_fixed_winding": forces,
    }


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [rounded(v) for v in obj]
    return round(float(obj), 10) + 0.


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = rounded(calculate(json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))))
    path = HERE / "results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != values:
            raise SystemExit("results mismatch")
        print("3589 OK")
    else:
        path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
