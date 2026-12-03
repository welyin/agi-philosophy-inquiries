"""Finite three-orbital-state cycle and the full two-rail charge pulse."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def hamiltonian(k):
    x, y, z = k
    return (np.sin(x) * PAULI[0] + np.sin(y) * PAULI[1]
            + (2 - np.cos(x) - np.cos(y) - np.cos(z)) * PAULI[2])


def upper_projector(k):
    energies, vectors = np.linalg.eigh(hamiltonian(k))
    assert energies[1] - energies[0] > 1e-8
    v = vectors[:, 1]
    return np.outer(v, v.conj())


def oriented_cycle():
    cycle = np.zeros((8, 8))
    for a, b, c in itertools.product(range(2), repeat=3):
        cycle[4*b+2*c+a, 4*a+2*b+c] = 1
    return cycle


def spinor_witness():
    step = np.pi / 3
    cycle = oriented_cycle()
    outputs = []
    for sign in (1, -1):
        node = np.array([0, 0, sign * np.pi / 2])
        states = [upper_projector(node + step * axis) for axis in np.eye(3)]
        joint = np.kron(np.kron(states[0], states[1]), states[2])
        z = np.trace(cycle @ joint)
        assert np.allclose(z, np.trace(states[0] @ states[1] @ states[2]))
        assert abs(z.imag - sign * 3 / 16) < 1e-12
        # An independently mixed internal doublet is also cycled by a whole-payload gate.
        uniform_internal = np.eye(8)/8
        assert abs(np.trace(cycle @ uniform_internal) - 1/4) < 1e-13
        outputs.append([round(z.real, 10), round(z.imag, 10)])
    # L1 radius 1/40. Normalization of a nonzero vector changes by at most
    # twice the vector error divided by its original norm.
    error = (2 + 2 / math.sqrt(3)) / 80
    return {"cyclic_trace_real_imag_plus_minus": outputs,
            "minimum_absolute_imaginary_signal_radius_1_over_40": round(3/16 - error, 12),
            "whole_object_imag_abs_if_independent_mixed_weak_doublets": 3/64}


def rail_witness():
    length = 24
    identity = np.eye(length)
    shift = np.roll(identity, -1, axis=0)
    splitter = np.kron(np.array([[1, 1], [1, -1]]) / np.sqrt(2), identity)
    phase_shift = np.block([[identity, 0*identity], [0*identity, -1j*shift]])
    b = splitter @ phase_shift @ splitter
    bright = np.zeros((2 * length, 2 * length))
    bright[:length, :length] = identity
    charge = b.conj().T @ bright @ b
    assert np.allclose(charge @ charge, charge)
    center = np.eye(2*length) - 2*charge
    assert np.allclose(center.conj().T @ center, np.eye(2*length))
    for n in range(length):
        k = 2*np.pi*n/length
        wave = np.exp(1j * k * np.arange(length)) / np.sqrt(length)
        f = (1 + np.sin(k))/2
        for rail, fraction in enumerate((f, 1-f)):
            state = np.zeros(2 * length, complex)
            state[rail*length:(rail+1)*length] = wave
            assert abs(np.vdot(state, charge @ state) - fraction) < 1e-12
            out = (center @ state).reshape(2, length)
            assert abs(np.linalg.norm(out[1-rail])**2 - 4*f*(1-f)) < 1e-12
    return {"charge_fraction_at_plus_on_rail_0_1": [1, 0],
            "charge_fraction_at_minus_on_rail_0_1": [0, 1],
            "full_rail_center_transfer_k_zero": 1,
            "wrong_port_weight_bound_width_pi_over_12": round(math.sin(math.pi/24)**2, 12),
            "center_transfer_bound_width_pi_over_12": round(math.sin(math.pi/12)**2, 12)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = {**spinor_witness(), **rail_witness()}
    path = ROOT / "independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print("2633 independent", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
