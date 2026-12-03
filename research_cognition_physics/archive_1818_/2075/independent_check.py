"""Quench a scalar rotor ground mode; read kinetic energy and old material partners."""
import argparse
import hashlib
import json
from math import cos, pi, sin, sqrt
from pathlib import Path

import numpy as np


def prettify(x):
    return round(float(x), 10) + 0.0


def same(x, y):
    np.testing.assert_allclose(x, y, atol=2e-12, rtol=2e-12)


def project(v):
    return np.outer(v, v.conj())


def su3_generators():
    basis = []
    for left, right in [(0, 1), (0, 2), (1, 2)]:
        e = np.zeros((3, 3), complex)
        e[left, right] = 1
        basis.extend([(e + e.T)/2, (e - e.T)/(2j)])
    basis.extend([np.diag([1, -1, 0])/2, np.diag([1, 1, -2])/(2*sqrt(3))])
    return basis


def check_material_operators():
    identity = np.eye(9)
    generators = su3_generators()
    same(sum(t@t for t in generators), 4*np.eye(3)/3)
    left = [np.kron(t, np.eye(3)) for t in generators]
    shift = np.roll(np.eye(3), 1, axis=0)
    clock = np.diag(np.exp(2j*pi*np.arange(3)/3))
    unitaries = [np.linalg.matrix_power(shift, a)@np.linalg.matrix_power(clock, b)
                 for a in range(3) for b in range(3)]
    mean_p = np.zeros((9, 9), complex)
    gram = np.zeros((18, 18), complex)
    # These samples reproduce the first projector moment; derivative tests use the full generators.
    test_rotation = (np.cos(.37)*np.eye(3) + 2j*sin(.37)*generators[0]).astype(complex)
    test_rotation[2, 2] = 1
    for index, unitary in enumerate(unitaries + [test_rotation@clock]):
        same(unitary.conj().T@unitary, np.eye(3))
        same(np.linalg.det(unitary), 1)
        p = project(unitary.reshape(-1)/sqrt(3))
        adjoint = (9*p - identity)/sqrt(8)
        columns = np.hstack([identity, adjoint])
        casimir_on_p = sum(t@t@p - 2*t@p@t + p@t@t for t in left)
        same(casimir_on_p, 3*(p - identity/9))
        same(p@columns, columns@np.kron(BOND, identity))
        same(np.trace(adjoint), 0)
        four_indices = adjoint.reshape(3, 3, 3, 3)
        same(np.trace(four_indices, axis1=0, axis2=2), np.zeros((3, 3)))
        same(np.trace(four_indices, axis1=1, axis2=3), np.zeros((3, 3)))
        if index < 9:
            mean_p += p/9
            gram += columns.conj().T@columns/9
    same(mean_p, identity/9)
    same(gram, np.eye(18))


BOND = project(np.array([1, sqrt(8)])/3)
FREE = np.diag([0.0, 3.0])  # B is the unit of energy


def spectrum(g):
    energies, vectors = np.linalg.eigh(FREE - g*BOND)
    gap = sqrt(9 - 14*g/3 + g*g)
    same(energies, [(3-g-gap)/2, (3-g+gap)/2])
    weights = np.diag(vectors.T@BOND@vectors)
    same(weights, [(1+(g-7/3)/gap)/2, (1-(g-7/3)/gap)/2])
    for energy in energies:
        same(1/g, (1/(-energy) + 8/(3-energy))/9)
    return energies, vectors, weights


def read_pulse(g, time):
    energies, vectors, _ = spectrum(g)
    amplitudes = vectors@(np.exp(-1j*time*energies)*vectors[0, :])
    probability = abs(amplitudes[1])**2
    bond = np.vdot(amplitudes, BOND@amplitudes).real
    gap = energies[1] - energies[0]
    same(probability, 32*g*g/(81*gap*gap)*sin(time*gap/2)**2)
    same(bond, 1/9 + 3*probability/g)
    same(g*(bond - 1/9), 3*probability)
    return {"time_B_over_hbar": prettify(time), "octet_energy_probability": prettify(probability),
            "old_entangled_pair_return": prettify(abs(amplitudes[0])**2),
            "interaction_bond_probability": prettify(bond),
            "net_switch_work_over_B": prettify(g*(bond-1/9))}


def calculate():
    check_material_operators()
    g = 27/7
    gap = 12*sqrt(2)/7
    peak = pi/gap
    rows = [read_pulse(g, multiple*peak) for multiple in [0, .5, 1, 2]]
    octet = np.diag([0., 1.])
    state = np.array([0., 1.])
    forward = np.linalg.norm(BOND@octet@state)**2
    reverse = np.linalg.norm(octet@BOND@state)**2
    same([forward, reverse], [8/9, 64/81])
    for ratio in [.5, 2., g, 10.]:
        read_pulse(ratio, .73)
    original_energies, _, original_weights = spectrum(10.)
    robust_p = cos(.1)**2/1.01
    # Local coincidence effects from two independent four-basis settings on the two pairs.
    bell3 = project(np.eye(3).reshape(-1)/sqrt(3))
    accept = (np.eye(9) + 3*bell3)/4
    both = np.kron(accept, accept)
    addr = np.eye(3).reshape(-1)/sqrt(3)
    p = project(addr)
    def pair_ordered_choi(operator):
        return operator.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(-1)/3
    tests = [pair_ordered_choi(np.eye(9)), pair_ordered_choi((9*p-np.eye(9))/sqrt(8)),
             pair_ordered_choi(np.eye(9)-2*p)]
    # A fixed adjoint component at a point need not preserve every input, but this Choi has norm one.
    for state, expected in zip(tests, [1., 1/16, 17/27]):
        same(np.vdot(state, state), 1)
        same(np.vdot(state, both@state), expected)
    return {"bare_rotor_center_character": 0, "quench_g_over_B": prettify(g),
            "energy_gap_over_B": prettify(gap), "hold_samples": rows,
            "original_B_over_g_0.1_low_energy_over_g": prettify(original_energies[0]/10),
            "original_B_over_g_0.1_low_mode_bond": prettify(original_weights[0]),
            "peak_joint_octet_then_bond": prettify(forward),
            "peak_joint_bond_then_octet": prettify(reverse),
            "fixed_orientation_unconditional_Bell_return_floor": prettify(49/81),
            "old_four_basis_double_click_peak": prettify(1/16),
            "old_four_basis_double_click_fixed_orientation_floor": prettify(17/27),
            "two_independent_root_eligibility": prettify(9/64),
            "double_click_peak_per_two_ready_roots_with_ideal_delivery": prettify(9/1024),
            "max_dynamic_Bell_return_with_specified_control_errors": prettify(1-robust_p)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(calculate(), indent=2) + "\n").encode("utf-8")
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        if path.read_bytes() != payload:
            raise SystemExit("stored rotor/partner predictions differ")
    else:
        path.write_bytes(payload)
    print("2075 scalar rotor and material partner", hashlib.sha256(payload).hexdigest()[:12])
