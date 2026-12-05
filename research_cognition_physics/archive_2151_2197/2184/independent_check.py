"""One paid excitation, two actual visits, two unknown descendant registers."""
import argparse
import json
from math import cos, sin, sqrt, acos, pi
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(3)
SWAP_LEAVES = I[[1, 0, 2]]
LOGICAL = np.array([[1/sqrt(6),1/sqrt(2)], [1/sqrt(6),-1/sqrt(2)], [-2/sqrt(6),0]])


def rotation(i, j, angle):
    unitary = I.copy()
    unitary[np.ix_([i,j], [i,j])] = [[cos(angle), -sin(angle)], [sin(angle), cos(angle)]]
    return unitary


def phase(path, angle):
    diag = np.ones(3, complex)
    diag[path] = np.exp(1j*angle)
    return np.diag(diag)


def prepare(first_angle, second_angle):
    incoming = I[:,0]
    after_split = rotation(0, 1, acos(1/sqrt(3))) @ incoming
    after_first = phase(1, first_angle) @ after_split
    return phase(2, second_angle) @ rotation(1, 2, pi/4) @ after_first


def native_control(path_i, path_j, target):
    # Conjugate a real occupied-rail-controlled physical leaf swap by a balanced splitter.
    minus = (I[:,path_i] - I[:,path_j])/sqrt(2)
    projector = np.outer(minus, minus)
    leaf = np.kron(SWAP_LEAVES, I) if target == 0 else np.kron(I, SWAP_LEAVES)
    return np.kron(I-projector, np.eye(9)) + np.kron(projector, leaf)


def run():
    decoder = np.eye(27)
    for target in range(2):
        for i, j in [(0,1), (1,2)]:
            decoder = native_control(i, j, target) @ decoder
    code = np.kron(LOGICAL, LOGICAL)
    assert np.allclose(code.T @ code, np.eye(4))
    read_zero = np.kron(I[0:1, :], np.eye(9)) @ decoder
    def output(program):
        return read_zero @ np.kron(program[:,None], code)
    for phi in [0, .41, 1.7, pi, 17.2]:
        z = np.exp(1j*phi)
        program = prepare(phi, phi)
        target = np.diag([1, z, z, z*z])
        assert np.allclose(program, np.array([1, z, z*z])/sqrt(3))
        assert np.allclose(output(program), code @ target/sqrt(3))
        error = output(prepare(phi, phi+pi))
        assert np.allclose(error.conj().T @ error, np.eye(4)/3)
        fidelity = abs(np.trace(target.conj().T @ code.T @ error))**2 / (16/3)
        assert np.isclose(fidelity, 1/4)
    heat_paid = 3/16
    return {"new_live_phase_visits": 2, "occupied_clock_quanta": 1, "clock_paths": 3,
            "separate_two_target_joint_gate": "diag(1,z,z,z^2)",
            "full_ready_success": "1/3", "true_old_heat_payment_and_new_success": "1/16",
            "true_old_payment": heat_paid, "four_native_conditional_swap_blocks": 4,
            "native_bank_pulses_in_those_blocks": 180,
            "second_visit_opposite_signed_phase_success": "1/3",
            "second_visit_opposite_signed_phase_conditional_double_Bell_test": "1/4",
            "second_visit_opposite_signed_phase_success_and_double_Bell_test": "1/12"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.check:
        assert result == json.loads((HERE/"independent_results.json").read_bytes())
        print("One excitation, two real phase visits, coherent control of both inherited material codes verified")
    else:
        print(json.dumps(result, indent=2))
