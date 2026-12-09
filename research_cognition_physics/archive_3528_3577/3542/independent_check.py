"""Two transverse ultrasound ports and the full four-Cr comparison sample."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np


def bond_operator(i, j, states, index):
    spin = 1.5
    matrix = np.zeros((len(states), len(states)))
    for col, doubled in enumerate(states):
        m_i, m_j = doubled[i] / 2, doubled[j] / 2
        matrix[col, col] = m_i * m_j
        for direction in (-1, 1):
            changed = list(doubled)
            changed[i] += 2 * direction
            changed[j] -= 2 * direction
            row = index.get(tuple(changed))
            if row is None:
                continue
            norm_i = spin * (spin + 1) - m_i * (m_i + direction)
            norm_j = spin * (spin + 1) - m_j * (m_j - direction)
            matrix[row, col] = math.sqrt(norm_i * norm_j) / 2
    return matrix


def tetrahedron():
    positions = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    propagation = np.array([1, 1, 0]) / math.sqrt(2)
    polarizations = [np.array([1, -1, 0]) / math.sqrt(2), np.array([0, 0, 1])]
    states = list(itertools.product((-3, -1, 1, 3), repeat=4))
    index = {state: i for i, state in enumerate(states)}
    h = np.zeros((len(states), len(states)))
    forces = np.zeros((2, len(states), len(states)))
    weights = []
    for i, j in itertools.combinations(range(4), 2):
        difference = positions[j] - positions[i]
        direction = difference / np.linalg.norm(difference)
        w = [np.dot(direction, propagation) * np.dot(direction, e) for e in polarizations]
        weights.append(w)
        bond = bond_operator(i, j, states, index)
        h += bond
        for force, weight in zip(forces, w):
            force += weight * bond
    assert all(np.max(np.abs(h @ op - op @ h)) < 1e-12 for op in forces)
    energy, basis = np.linalg.eigh(h)
    ground = energy < energy[0] + 1e-8
    in_basis = [basis.T @ op @ basis for op in forces]
    assert np.count_nonzero(ground) == 4
    assert np.max(np.abs(in_basis[1][ground][:, ground])) < 1e-10
    rows = {}
    for temp in (.05, .5, 1., 2., 10., 1e5):
        boltzmann = np.exp(-(energy - energy[0]) / temp)
        p = boltzmann / sum(boltzmann)
        variance = [float(p @ np.sum(op * op, axis=1) - (p @ np.diag(op)) ** 2)
                    for op in in_basis]
        rows[str(temp)] = {"chi_t_times_J_over_slope_squared": variance[0] / temp,
                           "chi_44_times_J_over_slope_squared": variance[1] / temp}
    return {"Hilbert_dimension": len(states), "ground_singlets": int(sum(ground)),
            "geometry_sum_squared_t_44": np.sum(np.array(weights) ** 2, axis=0).tolist(),
            "finite_nonzero_frequency_retarded_spectral_weights": [0, 0],
            "equilibrated_isothermal": rows}


def calculate():
    def fitted_tetragonal(temp):
        return (temp - .7) / (temp + 14.)

    ratio_t = fitted_tetragonal(13.) / fitted_tetragonal(50.)
    # Rounded scale described in the main text; no raw velocities or covariance used.
    ratio_trigonal = 1.01
    frequency = 30e6
    return {"source": "10.1103/PhysRevB.86.144413",
            "ultrasound_frequency_Hz": frequency,
            "photon_equivalent_meV": 4.135667696e-12 * frequency,
            "omega_tau_unity_ns": 1e9 / (2 * math.pi * frequency),
            "Debye_max_tau_ns_for_90pct_equil_real_response": 1e9 / (6 * math.pi * frequency),
            "reported_or_fitted": {"Mg_TN_K": 13, "C44_minimum_about_K": 50,
                                   "fitted_Ct_Tc_theta_K": [.7, -14.],
                                   "approx_C44_recovery_fraction": .01},
            "between_50K_and_13K_plus": {
                "Ct_ratio_from_fit": ratio_t,
                "C44_ratio_from_prose_scale": ratio_trigonal,
                "equal_length_double_ratio_of_transverse_flight_times": math.sqrt(ratio_trigonal / ratio_t)},
            "isolated_tetrahedron_control": tetrahedron()}


def tidy(obj):
    if isinstance(obj, dict):
        return {k: tidy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [tidy(v) for v in obj]
    if isinstance(obj, float):
        return 0. if abs(obj) < 1e-13 else float(f"{obj:.9g}")
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    table = tidy(calculate())
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != table:
            raise SystemExit("3542 independent results mismatch")
        print("3542 independent OK")
    else:
        path.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
