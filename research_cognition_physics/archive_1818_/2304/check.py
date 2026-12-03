"""Compute same-jump box-heat phases, using a finite classical endpoint record."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def prior_module(data):
    path = HERE.parents[1] / data["prior_program"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != data["prior_program_sha256"]:
        raise ValueError("Frozen four-charge-state rate source changed")
    spec = importlib.util.spec_from_file_location("koski_rates", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def channel_kernel_parameters(data, prior):
    model = data["model"]
    quantum = prior.KB * model["J_over_kB_kelvin"]
    voltage = model["voltage_microvolt"] * 1e-6
    events = []
    for x, (n, box) in enumerate(prior.STATES):
        # Both kinds of single flip change the interaction energy by the same amount.
        heat_units = (2*n-1)*(2*box-1)
        box_dst = prior.STATES.index((n, 1-box))
        system_dst = prior.STATES.index((1-n, box))
        box_rate = prior.rate(-heat_units*quantum, model["box_ohm"], model["temperature_kelvin"])
        events.append((x, box_dst, box_rate*1e-9, heat_units))
        for sign in (1, -1):
            mu = sign * prior.E*voltage/2
            energy_cost = -heat_units*quantum - mu*(1-2*n)
            rate = prior.rate(energy_cost, model["system_ohm"], model["temperature_kelvin"])
            events.append((x, system_dst, rate*1e-9, 0))
    return events, quantum


def generator(events, angle):
    matrix = np.zeros((4, 4), dtype=complex)
    for x, y, rate, mark in events:
        matrix[x, x] -= rate
        matrix[y, x] += rate*np.exp(1j*angle*mark)
    return matrix


def kernel(matrix, duration):
    """Uniformization. Split to Poisson mean <=1; each short tail is < 2/21!."""
    max_rate = max(-matrix.diagonal().real)
    steps = max(1, math.ceil(max_rate*duration))
    mean = max_rate*duration/steps
    jump = np.eye(4) + matrix/max_rate
    term = np.eye(4)*math.exp(-mean)
    total = term.copy().astype(complex)
    for k in range(1, 21):
        term = (jump @ term)*(mean/k)
        total += term
    return np.linalg.matrix_power(total, steps)


def stationarity(matrix):
    lhs = matrix.real.copy()
    lhs[-1] = 1
    return np.linalg.solve(lhs, [0., 0., 0., 1.])


def double_flip_coefficient(events, p, angle):
    weights = dict()
    for src, dst, rate, mark in events:
        weights[src, dst] = weights.get((src, dst), 0.) + rate
    coefficient = 0.
    # State list 00,01,10,11. XOR 1 flips box, XOR 2 flips system.
    for x in range(4):
        end = x ^ 3
        a = weights[x, x ^ 2]*weights[x ^ 2, end]
        b = weights[x, x ^ 1]*weights[x ^ 1, end]
        coefficient += p[x]*(a+b-abs(a*np.exp(1j*angle)+b*np.exp(-1j*angle)))/4
    return coefficient


def calculate(data):
    prior = prior_module(data)
    events, quantum = channel_kernel_parameters(data, prior)
    g = generator(events, 0)
    p = stationarity(g)
    duration = data["total_ns"]
    box_power = sum(p[x]*rate*mark for x, _, rate, mark in events)*quantum*1e27
    frozen = prior.evaluate(data["model"]["voltage_microvolt"]*1e-6)
    np.testing.assert_allclose(p, frozen["stationary_probability"], atol=2e-15)
    assert abs(box_power - frozen["heat_D_aW"]) < 1e-10
    results = []
    for ratio in data["phase_over_pi"]:
        angle = math.pi*ratio
        tilted = generator(events, angle)
        coefficient = double_flip_coefficient(events, p, angle)
        rows = []
        for m in data["subdivisions"]:
            dt = duration/m
            characteristic = kernel(tilted, dt)
            transition = kernel(g, dt).real
            np.testing.assert_allclose(transition.sum(axis=0), np.ones(4), atol=5e-13, rtol=0)
            assert (abs(characteristic) <= transition + 4e-14).all()
            # Normalize numerical evaluations of stochastic matrices before powers.
            amplitudes = abs(characteristic)/transition.sum(axis=0)
            fidelity = (1+sum(np.linalg.matrix_power(amplitudes, m) @ p))/2
            if ratio in (0., 1.):
                assert abs(fidelity-1) < 5e-11
            else:
                assert 0.5 < fidelity < 1
            rows.append({"samples": m, "gap_ns": dt, "fidelity": round(float(fidelity), 9)})
        if ratio == 0.5:
            assert all(a["fidelity"] < b["fidelity"] for a, b in zip(rows, rows[1:]))
            dt = 0.0001
            scaled = sum((kernel(g, dt).real - abs(kernel(tilted, dt))) @ p)/(2*dt**2)
            assert abs(scaled/coefficient-1) < 0.002
        results.append({"phase_over_pi": ratio, "coarse_loss_coefficient_per_ns2":
                        round(float(coefficient), 11), "sampling": rows})
    return {"round": 2304, "diagnostic_box_heat_aW": round(box_power, 8),
            "total_ns": duration, "stationary_model": True,
            "material_probe_measured": False, "subdivision_tests": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE/"inputs.json").read_bytes())
    payload = (json.dumps(calculate(data), indent=2, allow_nan=False)+"\n").encode()
    target = HERE / "results.json"
    if args.check:
        if target.read_bytes() != payload:
            raise SystemExit("2304 result mismatch")
    else:
        with target.open("xb") as handle:
            handle.write(payload)
    print("2304", hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
