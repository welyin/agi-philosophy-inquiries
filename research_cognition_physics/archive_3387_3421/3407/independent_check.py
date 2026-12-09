"""Two mobile two-level emitters, four traveling modes, exactly two excitations."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DIRECTIONS = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
WEIGHTS = np.array([.3, .3, .2, .2])
MU = 64
SPRINGS = np.array([2., 3.])
TIMES = [.05, .4, 1.2]
OMEGA = np.sqrt(SPRINGS / MU)
VAR = 1 / (2 * MU * OMEGA)
TARGET = (0, 0, 1, 0, 1, 0)


def short_limit(R):
    q = DIRECTIONS[0] - DIRECTIONS[2]
    visibility = np.exp(-np.dot(VAR, q**2) / 2)
    phase = q @ R
    factor = 1 + visibility * math.cos(phase)
    exchange_kinetic = (q @ q) / (8 * MU * factor)
    return {
        "return_overlap": float(visibility),
        "probability_over_t4": 2 * WEIGHTS[0] * WEIGHTS[2] * factor,
        "mean_relative_position_minus_initial": (-VAR * q * visibility * math.sin(phase) / factor).tolist(),
        "relative_px_py": q[0] * q[1] / (4 * factor),
        "relative_kinetic_increase": float(exchange_kinetic),
        "centre_of_mass_kinetic": float(np.sum((DIRECTIONS[0]+DIRECTIONS[2])**2)/(8*MU)),
    }


def evolution(R, levels):
    states = [s for s in itertools.product(range(2), range(2), *[range(3)] * 4) if sum(s) == 2]
    ids = {s: i for i, s in enumerate(states)}
    number = np.arange(levels)
    ann = np.diag(np.sqrt(number[1:]), 1)
    coord = [(ann + ann.T) * math.sqrt(v) for v in VAR]
    momentum = [(ann - ann.T) / (2j * math.sqrt(v)) for v in VAR]
    lattice_states = np.zeros((len(states), levels, levels), complex)
    lattice_states[ids[(1, 1, 0, 0, 0, 0)], 0, 0] = 1
    free_osc = OMEGA[0] * number[:, None] + OMEGA[1] * number[None, :]
    diagonal = []
    edges = []
    for i, state in enumerate(states):
        total_photon_k = np.array(state[2:]) @ DIRECTIONS
        diagonal.append(free_osc + total_photon_k @ total_photon_k / (8 * MU))
        for atom, mode in itertools.product(range(2), range(4)):
            if not state[atom]:
                continue
            target = list(state)
            target[atom] -= 1
            target[2+mode] += 1
            axis = mode // 2
            kick = -DIRECTIONS[mode, axis] * (atom - .5)
            x, basis = np.linalg.eigh(coord[axis])
            unitary = (basis * np.exp(1j * kick * (x + R[axis]))) @ basis.T
            transfer = np.sqrt(WEIGHTS[mode] * target[2+mode]) * unitary
            edges.append((i, ids[tuple(target)], axis, transfer))
    diagonal = np.array(diagonal)

    def H(psi):
        out = diagonal * psi
        for i, j, axis, shift in edges:
            if axis == 0:
                out[j] += shift @ psi[i]
                out[i] += shift.conj().T @ psi[j]
            else:
                out[j] += psi[i] @ shift.T
                out[i] += psi[j] @ shift.conj()
        return out

    def report(psi, time):
        state = psi[ids[TARGET]]
        probability = float(np.linalg.norm(state)**2)
        state = state / np.sqrt(probability)
        measured = lambda vector: float(np.vdot(state, vector).real)
        px, py = momentum[0] @ state, state @ momentum[1].T
        kinetic = (np.vdot(px, px).real + np.vdot(py, py).real) / (2 * MU)
        oscillator_energy = float((np.abs(state)**2 * free_osc).sum())
        return {
            "time": time,
            "joint_click_probability": probability,
            "joint_probability_over_t4": probability / time**4,
            "mean_relative_position_minus_initial": [measured(coord[0] @ state), measured(state @ coord[1].T)],
            "mean_relative_momentum": [measured(px), measured(py)],
            "relative_px_py": float(np.vdot(px, py).real),
            "relative_kinetic_increase": float(kinetic - OMEGA.sum()/4),
            "relative_oscillator_excitation": oscillator_energy,
            "unconditioned_energy_minus_initial": float(np.vdot(psi, H(psi)).real),
            "norm_error": abs(float(np.linalg.norm(psi)**2)-1),
        }

    rows = []
    last = 0.
    for time in TIMES:
        steps = math.ceil((time-last)/.21)
        dt = (time-last)/steps
        for _ in range(steps):
            term = lattice_states.copy()
            for n in range(1, 24):
                term = (-1j * dt / n) * H(term)
                lattice_states += term
        rows.append(report(lattice_states, time))
        last = time
    return rows


def make_results():
    out = {"units": "hbar=k=G=1; physical atom masses 2*mu; total momentum zero",
           "mu": MU, "springs": SPRINGS.tolist(), "position_variances": VAR.tolist(), "cases": {}}
    for name, sign in (("positive_y", 1), ("negative_y", -1)):
        R = np.pi * np.array([1/3, sign/2])
        limit = short_limit(R)
        coarse, fine = evolution(R, 7), evolution(R, 10)
        convergence = max(abs(a[key] - b[key]) for a, b in zip(coarse, fine)
                          for key in ("joint_click_probability", "relative_px_py", "relative_kinetic_increase"))
        assert convergence < 2e-7
        assert abs(fine[0]["joint_probability_over_t4"] / limit["probability_over_t4"] - 1) < .005
        assert abs(fine[0]["relative_px_py"] - limit["relative_px_py"]) < .002
        assert max(abs(row["unconditioned_energy_minus_initial"]) + row["norm_error"] for row in fine) < 1e-12
        out["cases"][name] = {"R": R.tolist(), "short_window": limit, "finite_windows": fine,
                              "max_truncation_change_7_to_10": convergence}
    return out


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key], b[key])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a,b):
            compare(x,y)
    elif isinstance(a, (float, np.floating)):
        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=3e-12), (a,b)
    else:
        assert a == b


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    opts = cli.parse_args()
    result = make_results()
    file = HERE / "independent_results.json"
    if opts.check:
        compare(result, json.loads(file.read_text(encoding="utf-8")))
        print("3407 independent --check passed")
    else:
        file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
