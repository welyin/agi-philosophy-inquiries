"""Reconstruct the three one-excitation modes and retain an entangled cargo."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def gate(generator, exposure):
    values, vectors = np.linalg.eigh(generator)
    return (vectors * np.exp(-1j * exposure * values)) @ vectors.T.conj()


def evaluate():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    fixture = json.loads((HERE / cfg["ports"]).read_text(encoding="utf-8"))
    docks = np.array(fixture["relation_docks"])
    length = np.linalg.norm(docks[1] - docks[0])
    c, v, gap, g = [cfg[k] for k in ("c", "speed", "gap", "exchange_rate")]
    gamma = 1 / math.sqrt(1 - v*v / (c*c))
    tau = length / (gamma*v)
    dt = length / v
    levels = np.array(cfg["ground_rest_energies"]) + gap * np.eye(3)
    energies, momenta = gamma * levels, gamma * levels * v / c**2
    phases = (momenta * length - energies * dt) / cfg["hbar"]
    np.testing.assert_allclose(phases, -tau * levels / cfg["hbar"])
    assert np.ptp(energies.sum(axis=1)) < 1e-12 and np.ptp(momenta.sum(axis=1)) < 1e-12
    assert np.ptp(phases.sum(axis=1)) < 1e-12
    splitter = gate(np.array([[0, g, 0], [g, 0, 0], [0, 0, 0]]), math.pi/(4*g))
    ready = np.array([0., 1., 0.])
    excited = splitter @ ready
    bell = np.array([1., 0., 0., 1.]) / math.sqrt(2)
    rows = []
    for delta in cfg["bias_rates"]:
        rate = math.hypot(2*g, delta)
        exposure = 2*math.pi/rate
        quadrature_delta = 2*g/math.sqrt(3)
        quadrature_time = 2*math.pi / math.hypot(2*g, quadrature_delta)
        assert exposure + quadrature_time + math.pi/(2*g) < tau
        matrix = np.array([[0, 0, g], [0, 0, 0], [g, 0, delta]])
        pulse = gate(matrix, exposure)
        chi = math.pi*(1 - delta/rate)
        np.testing.assert_allclose(pulse @ excited, [np.exp(1j*chi)*excited[0], excited[1], 0], atol=1e-12)
        scores = []
        for eta in cfg["which_overlaps"]:
            tags = np.array([[eta, math.sqrt(1-eta*eta)], [1, 0], [1, 0]])
            tagged = ((pulse @ excited)[:, None] * tags)
            output = splitter.T.conj() @ tagged
            weights = (np.abs(output)**2).sum(axis=1)
            target = (1+eta*math.cos(chi))/2
            np.testing.assert_allclose(weights, [1-target, target, 0], atol=1e-12)
            for index in range(2):
                amplitudes = np.outer(output[index], bell)
                cargo = amplitudes.T @ amplitudes.conj()
                np.testing.assert_allclose(cargo, weights[index]*np.outer(bell, bell), atol=1e-12)
            scores.append(float(weights[1]))
        quadrature = gate(np.array([[0, 0, g], [0, 0, 0], [g, 0, quadrature_delta]]), quadrature_time)
        shifted = abs((splitter.T.conj() @ quadrature @ pulse @ excited)[1])**2
        assert math.isclose(shifted, (1-math.sin(chi))/2, abs_tol=1e-12)
        rows.append({"bias": delta, "gate_proper_duration": exposure, "chi": chi,
                     "P_reference_for_overlaps": scores, "P_reference_quadrature_clean": shifted})
    return {"distance": length, "elapsed_lab": dt, "elapsed_proper": tau, "cargo_only_free_phase_difference": -gap*tau,
            "reference_only_free_phase_difference": gap*tau, "whole_free_phase_difference": 0,
            "compensated_delta_E": gamma*gap, "compensated_delta_p": gamma*gap*v/c**2,
            "total_energy": energies.sum(axis=1)[0], "total_momentum": momenta.sum(axis=1)[0],
            "clock_bias_compare": rows, "one_optional_pulse_tail_bound":4*cfg["phase_token_tail_norm_tolerance_per_end"]}


def compare(a, b):
    if isinstance(b, dict):
        assert a.keys() == b.keys()
        for key in b:
            compare(a[key], b[key])
    elif isinstance(b, list):
        assert len(a) == len(b)
        for left, right in zip(a, b):
            compare(left, right)
    else:
        np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    path = HERE / "results.json"
    if args.write:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        compare(json.loads(path.read_text(encoding="utf-8")), result)
    print(json.dumps(result))
