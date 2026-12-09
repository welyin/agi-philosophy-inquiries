"""Closed position interferometry and unconditional mechanical counting."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def field_profile(q, pitch, rippled):
    if rippled:
        return (q - pitch * np.sin(2 * np.pi * q / pitch) / (2 * np.pi),
                1 - np.cos(2 * np.pi * q / pitch))
    return q, np.ones_like(q)


def transfer(phase):
    link = np.array([[0, np.exp(-1j * phase)], [np.exp(1j * phase), 0]])
    return (np.eye(2) - 1j * link) / math.sqrt(2)


def local_gauge(q):
    return np.diag(np.exp(1j * np.array([0.71 + 0.9*q, -0.43 - 0.3*q*q])))


def bridge(d, g, sigma):
    pitch = 0.4
    move_time = 1.7
    nodes = np.linspace(-10*sigma, 10*sigma, 40001)
    gaussian = np.exp(-0.5*(nodes/sigma)**2) / (math.sqrt(2*math.pi)*sigma)
    step = nodes[1] - nodes[0]
    out = []
    for rippled in (False, True):
        phase_at_nodes, grad = field_profile(nodes, pitch, rippled)
        integrand = gaussian * grad * np.cos(phase_at_nodes)
        mean_force = -g * step * float(np.sum(integrand))
        assert abs(mean_force + 10*g*step*float(np.sum(integrand[::10]))) < 2e-12
        outcomes = {}
        for end in (pitch, pitch/4):
            theta, _ = field_profile(end, pitch, rippled)
            dynamical_phase = d * end * move_time / 2
            travel = np.diag(np.exp(-0.5j * dynamical_phase * np.array([1, -1])))
            gate0 = transfer(0)
            gate1 = transfer(theta + math.pi/2 + dynamical_phase)
            original = gate1 @ travel @ gate0
            w0, w1 = local_gauge(0), local_gauge(end)
            transformed = ((w1.conj().T @ gate1 @ w1)
                           @ (w1.conj().T @ travel @ w0)
                           @ (w0.conj().T @ gate0 @ w0))
            assert np.max(abs(transformed - w1.conj().T @ original @ w0)) < 2e-15
            measured = float(abs(original[0, 1])**2)
            assert abs(measured - (1 - math.sin(theta))/2) < 1e-14
            outcomes[str(end)] = {"loop_phase": float(theta), "probability_A": measured}
        local_k = float(field_profile(0.0, pitch, rippled)[1])
        out.append({"rippled": rippled, "phase_slope_at_zero": local_k,
                    "point_force_plus_y": -g*local_k, "finite_packet_force_plus_y": mean_force,
                    "point_transition_force_squared": (d/2)**2 + (g*local_k)**2,
                    "closed_two_transfer_counts": outcomes})
    assert abs(out[0]["finite_packet_force_plus_y"] + g*math.exp(-sigma*sigma/2)) < 1e-12
    return {"pitch": pitch, "translation_time": move_time, "width_rms": sigma, "samples": out}


def counting(size, gamma, g, omega, time, excited, thermal_n, efficiency):
    n = np.arange(size)
    thermal_ratio = thermal_n / (1 + thermal_n)
    initial_n = (1 - thermal_ratio) * thermal_ratio**n
    distribution = np.zeros(size)
    error_bound = thermal_ratio**size
    single_on_ground = None
    number_effect = np.zeros(size)
    number_effect[1:] = n[1:] * efficiency * (1-efficiency)**(n[1:]-1)
    for parity in (1, -1):
        spin = parity * (-1)**n
        coupling = gamma * np.diag(np.sqrt(n[1:]), 1)
        block = np.diag(omega*n + g*spin) + coupling + coupling.T
        energies, modes = np.linalg.eigh(block)
        evolution = (modes * np.exp(-1j * time * energies)) @ modes.T
        weight = initial_n * np.where(spin == 1, excited, 1-excited)
        distribution += (abs(evolution)**2) @ weight
        # Nonnegative upper bound on omitted flux from the last Jacobi site.
        last_bounds = abs(modes) @ abs(modes[-1, :])
        error_bound += weight @ np.minimum(1, 2*time*gamma*math.sqrt(size)*last_bounds)
        if parity == 1:
            single_on_ground = float(number_effect @ abs(evolution[:, 0])**2)
    assert abs(sum(distribution) + thermal_ratio**size - 1) < 1e-13
    p1 = float(number_effect @ distribution)
    return {"P0": float(distribution[0]), "P1": float(distribution[1]),
            "P_multiple": float(sum(distribution[2:])), "detected_exactly_one": p1,
            "detected_given_upper_and_ground": single_on_ground,
            "detected_from_multiple": p1 - efficiency*distribution[1],
            "diagonal_correlated_preparation_lower_bound": (excited - thermal_n)*single_on_ground,
            "cutoff_probability_error_estimate": float(error_bound)}


def result():
    settings = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    omega = settings["oscillator_frequency"]
    sigma = 1/math.sqrt(2 * settings["oscillator_mass"] * omega)
    g = math.pi/(2*settings["exchange_first_population_max_time"])
    d = settings["detuning_slope"]
    gamma = d*sigma/2
    time = math.pi/(2*gamma)
    gaussian_bound = 3 * math.sqrt(3)/(4*math.e)
    counts = [counting(s, gamma, g, omega, time, .92, .08, .77) for s in (30, 48)]
    for key in counts[0]:
        assert abs(counts[0][key] - counts[1][key]) < 3e-11
    robust = counts[1]["diagonal_correlated_preparation_lower_bound"]
    assert robust > gaussian_bound
    return {"magnetic_test": bridge(d, g, sigma),
            "zero_field_release": {"gamma": gamma, "time": time, "upper_probability": .92,
                                   "thermal_occupation": .08, "pure_loss_efficiency": .77,
                                   "gaussian_ceiling": gaussian_bound, "counts": counts[1],
                                   "cutoffs_tested": [30, 48],
                                   "min_detected_advantage_if_diagonal_correlated": robust-gaussian_bound}}


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(same(v, w) for v, w in zip(a, b))
    return math.isclose(a, b, rel_tol=2e-11, abs_tol=2e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    calculated = result()
    path = HERE/"independent_results.json"
    if args.check:
        assert same(calculated, json.loads(path.read_text(encoding="utf-8")))
        print("3646 independent OK")
    else:
        path.write_text(json.dumps(calculated, indent=2) + "\n", encoding="utf-8")
