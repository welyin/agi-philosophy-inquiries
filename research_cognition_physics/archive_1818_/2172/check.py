"""Run the original two-bit feedback inside a finite fixed-energy shell."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def original_cycle(theta):
    ident = np.eye(4)
    feedback = ident[:, [0, 3, 2, 1]]
    record = ident[:, [0, 1, 3, 2]]
    c, s = np.cos(theta), np.sin(theta)
    return record @ np.kron([[c, -s], [s, c]], np.eye(2)) @ feedback


def lift(gate, labels, full_basis):
    # One resonant block acts in the selected shell. Every other shell is idle.
    locations = [full_basis.index(label) for label in labels]
    unitary = np.eye(len(full_basis))
    unitary[np.ix_(locations, locations)] = gate
    energy = np.array([bits.bit_count() + bank for bits, bank in full_basis])
    assert np.allclose(unitary.T @ unitary, np.eye(len(full_basis)))
    assert np.allclose(energy[:, None] * unitary, unitary * energy)
    return unitary


def run():
    config = json.loads((HERE / "inputs.json").read_bytes())
    bank = config["battery_numbers"]
    total = config["total_number"]
    hot = config["thermal_high_probability"]
    basis = [(bits, level) for bits in range(8) for level in bank]
    shell = [(bits, total - bits.bit_count()) for bits in range(8)
             if total - bits.bit_count() in bank]
    units = np.eye(len(basis))

    def ket(bits):
        return units[:, basis.index((bits, total - bits.bit_count()))]

    v = original_cycle(config["seed_angle_over_pi"] * np.pi)
    two_steps = (v @ v)[:, 0]
    assert np.allclose(two_steps, 0.5)
    weights = np.bincount([k.bit_count() for k in range(4)], weights=two_steps**2)
    padded = np.pad(weights, (2, 2))
    independent_rate = 1 - np.abs(np.diff(padded, n=2)).sum()/4

    fresh_third = [label for label in shell if label[0] % 2 == 0]
    birth = lift(v, fresh_third, basis)
    input_pair = np.stack([ket(0), ket(2)], axis=1)
    born = birth @ input_pair
    e0 = (ket(0) + ket(6))/np.sqrt(2)
    e1 = (ket(4) - ket(2))/np.sqrt(2)
    d1 = (ket(4) + ket(2) - 2*ket(1))/np.sqrt(6)
    assert np.allclose(born, np.stack([e0, e1], axis=1))
    old = np.stack([e0, e1, d1], axis=1)
    cycle = np.eye(len(basis)) + (old[:, [1, 2, 0]] - old) @ old.T
    ix = [basis.index(x) for x in shell]
    transfer = lift(cycle[np.ix_(ix, ix)], shell, basis)
    target = np.stack([e1, d1], axis=1)
    assert np.allclose(transfer @ born, target)
    assert all(lev == total - 1 for idx, (_, lev) in enumerate(basis)
               if np.any(abs(target[idx]) > 1e-12))

    # Choi vector split into Kraus branches: each bank reading is actually made,
    # then its value is sealed. Projection uses the same low storage subspace.
    accept = 0.0
    bell_joint = 0.0
    for level in bank:
        selector = np.array([b == level for _, b in basis])
        logical_kraus = target.T @ transfer @ (selector[:, None] * born)
        accept += np.vdot(logical_kraus, logical_kraus).real / 2
        bell_joint += abs(np.trace(logical_kraus))**2 / 4
    assert np.isclose(accept, 3/4) and np.isclose(bell_joint, 3/8)

    # Full finite resonant heat collision on the prepared low states.
    raising = np.zeros((8, 8))
    for bit in (1, 2, 4):
        for bits in range(8):
            if not bits & bit:
                raising[bits | bit, bits] = 1
    low = np.stack([target[basis.index((i, total-1))] for i in range(8)])
    high = raising @ low
    assert np.allclose(high.T @ high, np.eye(2))
    assert np.allclose(raising.T @ low, 0) and np.allclose(raising.T @ high, low)
    gauge_h = np.kron(raising, [[0, 1], [0, 0]])
    eig, vec = np.linalg.eigh(gauge_h + gauge_h.T)
    heat_gate = (vec * np.exp(-0.5j * np.pi * eig)) @ vec.T
    for i in range(2):
        assert np.allclose(heat_gate @ np.kron(low[:, i], [1, 0]), np.kron(low[:, i], [1, 0]))
        assert np.allclose(heat_gate @ np.kron(low[:, i], [0, 1]), -1j*np.kron(high[:, i], [1, 0]))

    return dict(shell_dimension=len(shell), full_material_and_bank_dimension=len(basis),
                two_driven_cycles_populations=np.round(weights, 10).tolist(),
                independent_aligned_seed_storage=round(float(independent_rate), 10),
                shared_shell_storage=1, storage_with_sealed_postbirth_number=round(float(accept), 10),
                heat_and_old_Bell_clean=hot,
                heat_and_old_Bell_with_sealed_postbirth_number=round(float(hot*bell_joint), 10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = run()
    if args.check:
        assert results == json.loads((HERE / "results.json").read_bytes())
        print("Original feedback, finite resonant encoding, partner and thermal records verified")
    else:
        print(json.dumps(results, indent=2))
