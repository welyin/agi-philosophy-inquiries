"""Recover a material ancestry qubit after two role-sensitive phase pulses."""

import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SEED = HERE.parents[2] / "猜想" / "知行闭环的分化与物质生成猜想" / "闭环分化验证"
I = np.eye(2)
Y_BASIS = np.array([[1, 1], [1j, -1j]]) / math.sqrt(2)


def original_gate():
    sys.path.insert(0, str(SEED))
    try:
        from quantum_recursive_ports import ENCODE
        return ENCODE.copy()
    finally:
        sys.path.pop(0)


def echo(gate, left, angle):
    # Both source and apparatus may carry fixed, independently arbitrary vertex phases.
    pair = np.exp(.31j) * gate
    split = np.exp(-.27j) * np.kron(gate, I)
    pulse = Y_BASIS @ np.diag([1, np.exp(1j * angle)]) @ Y_BASIS.conj().T
    early = np.kron(pulse, I) @ pair
    inverse = pulse.conj().T
    late = np.kron(np.kron(inverse, I) if left else np.kron(I, inverse), I)
    encoded = split @ pair
    after = late @ split @ early
    decoded = encoded.conj().T @ after
    assert np.linalg.norm(after - encoded @ decoded) < 1e-13
    return decoded


def strong_tables():
    # Projective single-role phases here mean relative + versus - phases of each role.
    # The exact brackets below also test whether an independent whole-role phase is continuous.
    labels = ["N", "C"]
    rows = []
    for rule_n, rule_c in itertools.product(["CC", "CN", "NC"], ["NN", "NC", "CN"]):
        oriented, population = [], []
        for index, rule in enumerate([rule_n, rule_c]):
            oriented.append([int(index == j) - int(rule[0] == t) + int(rule[1] == t)
                             for j, t in enumerate(labels)])
            population.append([int(index == j) - rule.count(t) for j, t in enumerate(labels)])
        det = lambda m: int(m[0][0] * m[1][1] - m[0][1] * m[1][0])
        assert abs(det(population)) == rule_n.count("C") + rule_c.count("N") - 1
        rows.append([abs(det(oriented)), abs(det(population))])
    assert [r[0] for r in rows] == [1, 2, 0, 2, 3, 1, 0, 1, 1]
    return rows


def calculate():
    gate = original_gate()
    for i in (0, 1):
        vector = Y_BASIS[:, i]
        assert np.allclose(gate @ vector, np.kron(vector, Y_BASIS[:, 1 - i]))
    rows = {}
    initial = np.array([1., 0.])  # Balanced superposition in the original Y basis.
    partner_state = np.array([1, -2j, 3j, -4], dtype=complex) / math.sqrt(30)
    for turn in [0, .5, 1]:
        angle = math.pi * turn
        probabilities = []
        for left in [True, False]:
            matrix = echo(gate, left, angle)
            diagonal = [1, 1] if left else [np.exp(-1j*angle), np.exp(1j*angle)]
            assert np.allclose(matrix, Y_BASIS @ np.diag(diagonal) @ Y_BASIS.conj().T)
            return_probability = abs(initial @ matrix @ initial)**2
            partner_output = np.kron(matrix, I) @ partner_state
            bright = np.linalg.norm((partner_state + partner_output) / 2)**2
            # No controlled quarter turn is supplied by the stabilizer counterexample.
            probabilities.append([round(float(return_probability), 8),
                                  None if turn == .5 else round(float(bright), 8)])
            if turn == 1:
                assert np.allclose(partner_output, (1 if left else -1) * partner_state)
        rows[f"{turn:g}_pi"] = probabilities
    v, delta, offset = .96, .07, .05
    contrast = v * math.cos(delta + offset)
    h = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    basis_change = np.diag([1, 1j]) @ h
    reverse_target_copy = np.array([[0, 0], [1, 0], [0, 1], [0, 0]])
    assert np.allclose(np.kron(basis_change, basis_change) @ reverse_target_copy
                       @ basis_change.conj().T, gate)
    target = Y_BASIS @ np.array([1, np.exp(1j*math.pi/4)]) / math.sqrt(2)
    stabilizers = np.column_stack((I, h, Y_BASIS))
    best = max(abs(stabilizers.conj().T @ target)**2)
    assert np.isclose(best, (1+1/math.sqrt(2))/2)
    return {
        "echo_rows_L_R_each_known_neutral_return_and_bright_with_unknown_partner": rows,
        "two_role_tables_signed_and_population_determinant_magnitudes": strong_tables(),
        "example_visibility_pulse_phase_and_branch_offset_bounds": [v, delta, offset],
        "worst_signed_identification_probability": round((1+contrast)/2, 10),
        "minimum_separation_of_bright_probabilities": round(contrast, 10),
        "stabilizer_supplier_best_fidelity_to_eighth_turn": round(float(best), 10),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = calculate()
    wire = json.dumps(data, indent=2) + "\n"
    path = HERE / "independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8")) == data
    else:
        path.write_text(wire, encoding="utf8")
    print("1917 independent", hashlib.sha256(wire.encode()).hexdigest()[:12])
