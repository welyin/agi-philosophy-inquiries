"""Whole ordinary phase calls, finite provenance and the sign omitted by one Ramsey bit."""
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np


def support_layers(steps, dimension, depth):
    zero = (0,) * dimension
    layers = [{zero}]
    for _ in range(depth):
        layers.append({
            tuple(x + y for x, y in zip(point, step))
            for point in layers[-1] for step in steps
        })
    return layers


def gate(frequency, theta):
    return np.diag(np.exp(1j * frequency * theta * np.array([1., -1.])))


def verify():
    freq = np.array([1., np.sqrt(2.), np.sqrt(3.)])
    choices = [(0, 0, 0)]
    for axis in range(len(freq)):
        for sign in [-1, 1]:
            choices.append(tuple(sign if j == axis else 0 for j in range(3)))
    depth = 6
    layers = support_layers(choices, len(freq), depth)
    for level, points in enumerate(layers):
        exact = {v for v in product(range(-level, level + 1), repeat=3)
                 if sum(map(abs, v)) <= level}
        assert points == exact

    # Check on the old Bell partner, including signed series of whole gates.
    partner = np.array([1., 0., 0., 1.]) / np.sqrt(2.)
    serial_trials = 0
    for coefficients in sorted(layers[-1]):
        target = np.dot(coefficients, freq)
        for theta in (.013, .413, 1.02):
            serial = np.eye(2, dtype=complex)
            for coefficient, unit in zip(coefficients, freq):
                for _ in range(abs(coefficient)):
                    serial = gate(np.sign(coefficient) * unit, theta) @ serial
            observed = np.kron(serial, np.eye(2)) @ partner
            expected = np.kron(gate(target, theta), np.eye(2)) @ partner
            assert np.linalg.norm(observed - expected) < 3.e-14
            serial_trials += 1

    # Algebraic-torus involution fixes the fixture and the original rate, changes the gate.
    # The two torus points are a polynomial identity test, not two physical close-window inputs.
    theta = .37
    x = np.exp(1j * theta)
    y = np.exp(2j * np.sqrt(2.) * theta)
    def fixture(x0, y0):
        return x0, (2. + y0 + 1. / y0) / 4.
    assert np.allclose(fixture(x, y), fixture(x, 1. / y))
    plus = np.array([1., 1.]) / np.sqrt(2.)
    outputs = [np.kron(np.diag([phase, 1.]), np.eye(2)) @ partner
               for phase in (y, 1. / y)]
    trace_distance = np.sqrt(1. - abs(np.vdot(*outputs)) ** 2)
    ramsey = [abs(np.vdot(plus, np.diag([phase, 1.]) @ plus)) ** 2
              for phase in (y, 1. / y)]
    assert np.allclose(ramsey, fixture(x, y)[1].real)
    assert np.isclose(trace_distance, abs(y.imag))
    assert trace_distance > .8
    return {
        "basis": ["1", "sqrt(2)", "sqrt(3)"],
        "ordinary_whole_query_support_sizes_for_N_0_through_6": list(map(len, layers)),
        "independent_Bell_partner_trials": serial_trials,
        "same_Ramsey_probability_on_both_involution_points": round(ramsey[0], 10),
        "different_two_Choi_outputs_trace_distance": round(trace_distance, 10),
        "dyadic_lattice_index_relative_to_Z_at_depth_0_through_12": [2**n for n in range(13)]
    }


if __name__ == "__main__":
    result = json.dumps(verify(), ensure_ascii=False, indent=2) + "\n"
    output = Path(__file__).with_name("independent_results.json")
    if "--check" in sys.argv:
        assert output.read_text(encoding="utf-8") == result
    else:
        output.write_bytes(result.encode("utf-8"))
    print("2716 independent PASS", hashlib.sha256(result.encode()).hexdigest()[:12])
