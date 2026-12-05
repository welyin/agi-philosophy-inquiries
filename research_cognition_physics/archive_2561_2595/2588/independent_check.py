"""Three-fermion ring: physical receiver-frame twist, charge records, and two-axis bound."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SECTOR = [mask for mask in range(256) if bin(mask).count("1") == 3]
INDEX = {mask: i for i, mask in enumerate(SECTOR)}
DIM = len(SECTOR)
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])
I2 = np.eye(2)
PHI = np.array([1., 0., 0., 1.])/math.sqrt(2)


def occupancy(mask, site):
    return bin((mask >> (2*site)) & 3).count("1")


def hop(create, annihilate):
    matrix = np.zeros((DIM, DIM))
    for col, mask in enumerate(SECTOR):
        removed = mask & ~(1 << annihilate)
        if not mask & (1 << annihilate) or removed & (1 << create):
            continue
        swaps = bin(mask & ((1 << annihilate)-1)).count("1")
        swaps += bin(removed & ((1 << create)-1)).count("1")
        matrix[INDEX[removed | (1 << create)], col] = (-1)**swaps
    return matrix


def reflection():
    permutation = [0, 1, 6, 7, 4, 5, 2, 3]
    op = np.zeros((DIM, DIM))
    for col, mask in enumerate(SECTOR):
        moved = [permutation[k] for k in range(8) if mask & (1 << k)]
        inversions = sum(a > b for i, a in enumerate(moved) for b in moved[i+1:])
        op[INDEX[sum(1 << k for k in moved)], col] = (-1)**inversions
    return op


def initial_bell():
    state = np.zeros((DIM, 2))
    for old_reference in range(2):
        for side_spin in range(2):
            mask = ((1 << (2+side_spin)) | (1 << (4+old_reference)) |
                    (1 << (6+1-side_spin)))
            state[INDEX[mask], old_reference] = (-1)**side_spin / 2
    return state


def hamiltonian(hubbard):
    matrix = np.diag([hubbard * sum(occupancy(mask, k)==2 for k in range(4))
                      for mask in SECTOR])
    for left in range(4):
        right = (left+1) % 4
        for spin in range(2):
            forward = hop(2*left+spin, 2*right+spin)
            matrix -= forward + forward.T
    return matrix


def after_contact(matrix, duration, initial):
    levels, vectors = np.linalg.eigh(matrix)
    return vectors @ (np.exp(-1j*duration*levels)[:, None] * (vectors.conj().T @ initial))


def accepted_density(state):
    collected = {}
    for i, mask in enumerate(SECTOR):
        if occupancy(mask, 2) != 0 or occupancy(mask, 0) != 1:
            continue
        environment = mask & ~3
        spin = 0 if mask & 1 else 1
        rows = collected.setdefault(environment, np.zeros((2, 2), dtype=complex))
        rows[spin, :] = state[i, :]
    return sum(np.outer(rows.ravel(), rows.ravel().conj()) for rows in collected.values())


def numbers(density):
    s = np.trace(density).real
    p_bell = np.vdot(PHI, density @ PHI).real
    corr = [np.trace(density @ (np.eye(4) + np.kron(axis, axis))/2).real
            for axis in (X, Z)]
    low, high = max(0., sum(corr)-s), min(corr)
    assert low - 1e-12 <= p_bell <= high + 1e-12
    return s, p_bell, corr[0], corr[1]


def formatted(value):
    return 0.0 if abs(value) < 1e-11 else float(f"{value:.11g}")


def calculate():
    initial = initial_bell()
    mirror = reflection()
    assert DIM == 56 and np.allclose(mirror @ initial, initial)
    sx = sum((hop(2*j, 2*j+1) + hop(2*j+1, 2*j))/2 for j in range(4))
    h = hamiltonian(8.)
    duration = 1.
    ref = after_contact(h, duration, initial)
    s0 = np.trace(accepted_density(ref)).real
    assert 0 < s0 < 1
    output = []
    for theta in (0., math.pi/2, math.pi):
        phase = np.array([np.exp(-.5j*theta*(int(bool(k&1))-int(bool(k&2))))
                          for k in SECTOR])
        twisted = phase[:, None]*h*phase.conj()[None, :]
        assert np.allclose(mirror @ twisted, twisted @ mirror)
        assert np.linalg.norm(twisted @ sx - sx @ twisted) > 1. or theta == 0.
        evolved = after_contact(twisted, duration, initial)
        assert np.allclose(evolved, phase[:, None]*ref)
        assert np.allclose(abs(evolved)**2, abs(ref)**2)
        success, bell, cx, cz = numbers(accepted_density(evolved))
        assert np.isclose(s0, success)
        assert np.isclose(cz, success) and np.isclose(cx, bell)
        assert np.isclose(bell/success, math.cos(theta/2)**2)
        output.append({"terminal_Z_turn_over_pi": formatted(theta/math.pi),
                       "all_initial_singlet_preparations_success": formatted(success),
                       "joint_success_and_bell": formatted(bell),
                       "conditional_bell": formatted(bell/success),
                       "conditional_X_correct": formatted(cx/success),
                       "conditional_Z_correct": formatted(cz/success)})
    # All four Bell-diagonal directions have the required survivor marginals.
    attainable = []
    fx, fz = .94, .97
    for both in (fx+fz-1., min(fx, fz)):
        # order Phi+, Phi-, Psi+, Psi-
        weights = [both, fz-both, fx-both, 1+both-fx-fz]
        assert min(weights) >= -1e-12 and np.isclose(sum(weights), 1.)
        attainable.append([formatted(w) for w in weights])
    return {"fock_sector": DIM, "U_over_hopping": 8, "time_in_hbar_over_hopping": duration,
            "thermal_ticket_and_success_all_starts": formatted(4*s0/15),
            "same_ring_fixed_physical_receiver": output,
            "example_conditional_reliabilities_X_Z": [fx, fz],
            "endpoint_attaining_Bell_weights": attainable,
            "zero_errors_per_retained_axis_trials": 128,
            "two_axis_joint_confidence": .95,
            "conditional_bell_lower_bound": formatted(1-2*(1-.025**(1/128)))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = json.dumps(calculate(), ensure_ascii=False, indent=2) + "\n"
    target = HERE / "independent_results.json"
    if args.check:
        assert target.read_text(encoding="utf-8") == result
    else:
        target.write_text(result, encoding="utf-8")
    print("2588 independent OK", hashlib.sha256(result.encode()).hexdigest()[:12])
