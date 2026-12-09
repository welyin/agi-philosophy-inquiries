"""Test the U(3) area detector, a parity-preserving recombination and two light cones."""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
PARAM = json.loads((BASE / "inputs.json").read_text(encoding="utf-8"))
PAIRS = list(itertools.combinations(range(6), 2))


def wedge(u, v):
    return np.array([u[i]*v[j] - u[j]*v[i] for i, j in PAIRS])


def lift(matrix):
    return np.column_stack([wedge(matrix[:, i], matrix[:, j]) for i, j in PAIRS])


def majoranas():
    eye = np.eye(2)
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])
    axes = []
    for j in range(3):
        for factor in (x, y):
            result = np.array([[1]])
            for item in [z]*j + [factor] + [eye]*(2-j):
                result = np.kron(result, item)
            axes.append(result)
    return axes


def real_embedding(u):
    out = np.empty((6, 6))
    out[::2, ::2], out[::2, 1::2] = u.real, -u.imag
    out[1::2, ::2], out[1::2, 1::2] = u.imag, u.real
    return out


def wave_speeds(angle, perm_z):
    angle = math.radians(angle)
    k = np.array([math.sin(angle), 0, math.cos(angle)])
    inv_root = np.diag([1, 1, 1/math.sqrt(perm_z)])
    operator = inv_root @ (np.eye(3) - np.outer(k, k)) @ inv_root
    return np.sqrt(np.linalg.eigvalsh(operator)[1:])


def calculate():
    eye = np.eye(6)
    omega = sum(wedge(eye[2*j], eye[2*j+1]) for j in range(3))
    p0 = np.outer(omega, omega)/3
    J = real_embedding(1j*np.eye(3))
    plus = (np.eye(15) + lift(J))/2
    projectors = [p0, plus - p0, np.eye(15) - plus]
    dims = [round(np.trace(p)) for p in projectors]
    assert dims == [1, 8, 6]
    beta = PARAM["design_beta"]
    metric = np.eye(15) + beta*np.outer(omega, omega)
    invisible = 2*projectors[0] - projectors[1] + projectors[2]
    rng = np.random.default_rng(3108)
    gamma = majoranas()
    R = np.diag([1, -1, 1, -1, 1, 1])
    gate = gamma[1] @ gamma[3]
    for i in range(6):
        assert np.allclose(gate.conj().T @ gamma[i] @ gate, R[i, i]*gamma[i])
    for _ in range(18):
        u = np.linalg.qr(rng.normal(size=(3, 3)) + 1j*rng.normal(size=(3, 3)))[0]
        action = lift(real_embedding(u))
        assert all(np.allclose(action.T @ p @ action, p) for p in projectors)
        b = rng.normal(size=15)
        observable = sum(1j*w*gamma[i] @ gamma[j] for w, (i, j) in zip(b, PAIRS))
        assert abs(np.trace(observable @ observable)/8 - np.dot(b, b)) < 1e-12
        assert abs(observable[0, 0] + omega @ b) < 1e-12
        assert abs(np.dot(b, metric @ b) - np.dot(b, b) - beta*observable[0, 0]**2) < 1e-12
        frame = np.linalg.qr(rng.normal(size=(6, 2)))[0]
        simple = wedge(*frame.T)
        assert abs(simple @ invisible @ simple) < 1e-12
    b0 = omega/math.sqrt(3)
    b1 = (wedge(eye[0], eye[4]) + wedge(eye[1], eye[5]))/math.sqrt(2)
    def sector_weights(vector):
        return np.array([vector @ p @ vector for p in projectors])
    changes = np.stack([sector_weights(v)-sector_weights(lift(R) @ v) for v in (b0, b1)])
    assert np.allclose(changes, [[8/9, -8/9, 0], [0, 1, -1]])
    optics = {}
    for tilt in (0, 45, 90):
        coframe = np.stack([eye[0], math.cos(math.radians(tilt))*eye[1] +
                            math.sin(math.radians(tilt))*eye[2], eye[4]])
        assert np.allclose(coframe @ coframe.T, np.eye(3))
        norm_pair = float(omega @ wedge(coframe[0], coframe[1]))
        eps_z = 1 + beta*norm_pair**2
        optics[str(tilt)] = {}
        for angle in PARAM["design_light_angles_degrees_to_z"]:
            speeds = wave_speeds(angle, eps_z)
            angle_rad = math.radians(angle)
            prediction = math.sqrt(math.cos(angle_rad)**2 + math.sin(angle_rad)**2/eps_z)
            assert np.allclose(speeds, [prediction, 1])
            optics[str(tilt)][str(angle)] = [round(float(x), 8) for x in speeds]
    m = PARAM["independent_source_count_of_uniformly_coherent_pair_numbers"]
    reservoir_minus, reservoir_plus = np.zeros(m+2), np.zeros(m+2)
    reservoir_minus[:m], reservoir_plus[2:] = 1/math.sqrt(m), 1/math.sqrt(m)
    overlap = float(reservoir_minus @ reservoir_plus)
    assert abs(overlap - (1-2/m)) < 1e-12
    pulse = math.pi*658.2119569/(2*PARAM["two_dot_spectroscopy_model_t_equals_delta_microeV"])
    return {
        "round": 3108, "sector_real_dimensions": dims,
        "normalized_response_eigenvalues_on_trace_primitive_anti": [1+3*beta, 1, 1],
        "two_gate_comparison_rows_trace_primitive_anti": changes.round(10).tolist(),
        "conditional_phase_speeds_extraordinary_ordinary_by_label_and_wave_angles": optics,
        "finite_pair_reservoir_branch_overlap": round(overlap, 8),
        "isolated_pair_swap_duration_ps_from_spectroscopic_model": round(pulse, 5),
        "checked_complex_changes_of_basis_and_non_simple_readouts": 18,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    path = BASE / "results.json"
    if args.check:
        if result != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("3108 output mismatch")
        print("3108 main checks passed")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
