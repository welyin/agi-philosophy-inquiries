"""Rotor Casimirs, return instrument and crossed charge-carrying singlets."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I3 = np.eye(3)
I9 = np.eye(9)


def generators():
    matrices = []
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        matrix = np.zeros((3, 3))
        matrix[a, b] = 1
        matrices.extend([(matrix + matrix.T) / 2, (matrix - matrix.T) / (2j)])
    matrices.extend([np.diag([1, -1, 0]) / 2, np.diag([1, 1, -2]) / (2 * math.sqrt(3))])
    return matrices


def su3(rng):
    raw = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    unitary, _ = np.linalg.qr(raw)
    unitary[:, 0] /= np.linalg.det(unitary)
    return unitary


def density(psi):
    return np.outer(psi, psi.conj())


def sector_matrices(generators_):
    combined = [np.kron(t, I3) + np.kron(I3, t) for t in generators_]
    casimir = sum(t @ t for t in combined)
    casimirs, columns = np.linalg.eigh(casimir)
    np.testing.assert_allclose(casimirs, [4 / 3] * 3 + [10 / 3] * 6, atol=5e-15)
    low = columns[:, :3] @ columns[:, :3].conj().T
    high = columns[:, 3:] @ columns[:, 3:].conj().T
    swap = I9.reshape(3, 3, 3, 3).swapaxes(0, 1).reshape(9, 9)
    np.testing.assert_allclose(high - low, swap, atol=3e-15)
    return low, high, swap


def return_block(coupling, stiffness, low, high):
    # Exact representation eigenvalues precede the narrow-band time evolution.
    # Diagonalize the orbital mixing matrix, not a rounded 18 by 18 Casimir
    # with a spuriously split zero at the scale of the hopping energy.
    time = math.pi / coupling
    out = np.zeros((9, 9), dtype=complex)
    for detuning, sector in [(0.0, low), (2 * stiffness, high)]:
        energies, rotation = np.linalg.eigh([[0.0, coupling], [coupling, detuning]])
        phases = np.exp(-1j * energies * time)
        amplitude = np.sum(abs(rotation[0, :]) ** 2 * phases)
        out += amplitude * sector
    return out


def pair_state(crossed=False):
    # Axis order u,d,anti-u,anti-d. Each flavor occupies its original orbital.
    result = np.zeros((3, 3, 3, 3))
    for a in range(3):
        for b in range(3):
            result[a, b, b if crossed else a, a if crossed else b] = 1 / 3
    return result.reshape(9, 9)


def trial(coupling, stiffness, low, high, swap):
    gate = return_block(coupling, stiffness, low, high)
    plus = np.trace(high @ gate) / 6
    minus = np.trace(low @ gate) / 3
    # Solve the condition on the *measured* two route amplitudes,
    # including any common phase of the hopping route.
    ratio = -(plus + minus) / 2
    route = 1 / (1 + abs(ratio))
    bypass = ratio * route
    accepted = bypass * I9 + route * gate
    coefficient = np.trace(swap @ accepted) / 9
    prob = abs(coefficient) ** 2
    np.testing.assert_allclose(accepted, coefficient * swap, atol=2e-15)
    np.testing.assert_allclose(accepted.conj().T @ accepted, prob * I9, atol=2e-15)
    start = pair_state()
    goal = pair_state(True)
    np.testing.assert_allclose(swap @ start, goal, atol=1e-15)
    # Unknown partner, encoded using two independent gauge-invariant tensors.
    other = goal - (np.vdot(start, goal)) * start
    other /= np.linalg.norm(other)
    source = np.stack([start, 1j * other], axis=-1) / math.sqrt(2)
    target = np.einsum("ab,bjh->ajh", swap, source)
    actual = np.einsum("ab,bjh->ajh", accepted, source)
    np.testing.assert_allclose(actual, coefficient * target, atol=2e-15)
    branch_reveal = sum(abs(np.vdot(goal, tag @ (swap @ start))) ** 2 for tag in (low, high))
    # Both Casimir energies blindly set equal; the same analyzer sees a scalar I.
    blind = (bypass - route) * I9
    blind_state = blind @ start
    blind_p = np.linalg.norm(blind_state) ** 2
    blind_target = abs(np.vdot(goal, blind_state)) ** 2 / blind_p
    np.testing.assert_allclose([branch_reveal, blind_target], [5 / 9, 1 / 9])
    return {
        "forward_color_swap_probability": prob,
        "worst_success_norm_residual": float(np.linalg.norm(accepted - coefficient * swap, 2)),
        "partner_unconditional_probability": float(np.linalg.norm(actual) ** 2),
        "uncorrected_symmetric_amplitude": [float(plus.real), float(plus.imag)],
        "blind_gap_case_success_probability": float(blind_p),
        "blind_gap_conditional_target": float(blind_target),
        "leaked_sector_conditional_target": float(branch_reveal),
        "two_simple_hops_and_collision_seconds": 2 * math.pi / coupling * 6.582119569e-25,
    }


def run():
    basis = generators()
    low, high, swap = sector_matrices(basis)
    rng = np.random.default_rng(2850)
    left, right, link = (su3(rng) for _ in range(3))
    moved = right @ link @ left.conj().T
    first = np.kron(link, I3)
    both = np.kron(link, link)
    np.testing.assert_allclose(np.kron(moved, I3) @ np.kron(left, left),
                               np.kron(right, left) @ first, atol=2e-15)
    np.testing.assert_allclose(np.kron(moved, moved) @ np.kron(left, left),
                               np.kron(right, right) @ both, atol=2e-15)
    norm_error = max(np.linalg.norm(first.conj().T @ first - I9),
                     np.linalg.norm(both.conj().T @ both - I9))
    np.testing.assert_allclose(norm_error, 0.0, atol=7e-15)
    # Global Gauss condition with the two anti-carriers kept at the initial site.
    for pair in (pair_state(), pair_state(True)):
        for t in basis:
            tq = np.kron(t, I3) + np.kron(I3, t)
            tb = -tq.conj()
            np.testing.assert_allclose(tq @ pair + pair @ tb.T, 0.0, atol=2e-15)
    unlike = np.kron(basis[6], I3) - np.kron(I3, basis[6].conj())
    forbidden = np.linalg.norm(unlike @ swap - swap @ unlike, 2)
    assert forbidden > 1.5
    return {
        "casimir_multiplicities": [3, 6],
        "mixed_fundamental_antifundamental_naive_swap_commutator": float(forbidden),
        "nominal": trial(1e-15, .15, low, high, swap),
        "wide_band_control": trial(.21, .15, low, high, swap),
    }


def verify(expected, actual):
    if isinstance(actual, dict):
        assert expected.keys() == actual.keys()
        for key, value in actual.items():
            verify(expected[key], value)
    else:
        np.testing.assert_allclose(expected, actual, atol=3e-15, rtol=1e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    actual_data = run()
    result = HERE / "independent_results.json"
    if parser.parse_args().write:
        result.write_text(json.dumps(actual_data, indent=2) + "\n", encoding="utf8")
    else:
        verify(json.loads(result.read_text(encoding="utf8")), actual_data)
    print("2850 independent: SU(3) generators, Wilson maps, partner and charged cross pairing passed")
