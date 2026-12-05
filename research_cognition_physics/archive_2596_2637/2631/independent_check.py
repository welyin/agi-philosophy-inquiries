"""Check the material, its donor and both purifying partners in one state."""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
BLOCK = np.array([0, 0, 0, 1, 1])
RECIPIENT = np.array([2 / 7] * 3 + [1 / 14] * 2)
DONOR = np.array([4 / 15] * 3 + [1 / 10] * 2)


def closed_contact(transfer, swap_equal=False):
    """Partial rotations on genuinely mixed pairs; either route the equal blocks or leave them."""
    diagonal = np.sqrt(1 - transfer)
    off_diagonal = np.sqrt(transfer)
    unitary = np.eye(25, dtype=complex)
    for i in range(3):
        for j in range(3, 5):
            ij, ji = 5 * i + j, 5 * j + i
            unitary[np.ix_([ij, ji], [ij, ji])] = [
                [diagonal, 1j * off_diagonal], [1j * off_diagonal, diagonal]
            ]
    if swap_equal:
        # At full transfer an ordinary SWAP uses the same real phase in both
        # mixed directions; the equal-block swaps are important for the fidelity.
        assert transfer == 1
        return np.eye(25).reshape(5, 5, 25).transpose(1, 0, 2).reshape(25, 25)
    return unitary


def direct_readout(unitary):
    states = unitary.reshape(5, 5, 5, 5)
    # Final indices: recipient, donor, original recipient partner, donor partner.
    final = states * np.sqrt(RECIPIENT[:, None] * DONOR[None, :])[None, None, :, :]
    assert abs(np.linalg.norm(final) - 1) < 1e-12
    heat_weights = np.zeros(3)
    for old in range(5):
        for new in range(5):
            index = 1 + BLOCK[new] - BLOCK[old]
            heat_weights[index] += np.sum(abs(final[new, :, old, :]) ** 2)
    old_pair_overlap = np.einsum("abad,a->bd", final, np.sqrt(RECIPIENT))
    same_address = sum(np.sum(abs(final[a, :, a, :]) ** 2) for a in range(5))
    return heat_weights, np.linalg.norm(old_pair_overlap) ** 2, same_address


def feasibility_bound(heat):
    x = np.clip(heat / (1 / 5 - 1 / 7), 0, 1)
    root = np.sqrt(1 - x)
    return (4 / 5) * ((6 + root) / 7) ** 2 + (1 / 5) * ((1 + 6 * root) / 7) ** 2


def random_conserving(generator):
    full = np.zeros((25, 25), dtype=complex)
    total_energy = (BLOCK[:, None] + BLOCK[None, :]).ravel()
    for k in range(3):
        ids = np.flatnonzero(total_energy == k)
        n = len(ids)
        matrix = generator.normal(size=(n, n)) + 1j * generator.normal(size=(n, n))
        unitary, _ = np.linalg.qr(matrix)
        full[np.ix_(ids, ids)] = unitary
    return full


def rational(value):
    return str(Fraction(float(value)).limit_denominator(10000))


def check():
    for x in [0, 1 / 16, 1 / 4, 3 / 4, 15 / 16, 1]:
        weights, fidelity, _ = direct_readout(closed_contact(x))
        heat = weights[2] - weights[0]
        assert abs(heat - x * 2 / 35) < 1e-12
        assert abs(fidelity - feasibility_bound(x * 2 / 35)) < 1e-8
    rng = np.random.default_rng(2631)
    for _ in range(64):
        unitary = random_conserving(rng)
        weights, fidelity, _ = direct_readout(unitary)
        heat = weights[2] - weights[0]
        assert 0 <= heat <= 2 / 35 and fidelity <= feasibility_bound(heat) + 1e-12
    w, keep, address_keep = direct_readout(closed_contact(1))
    w_swap, lose, address_swap = direct_readout(closed_contact(1, swap_equal=True))
    assert np.allclose(w, w_swap)
    assert [rational(x) for x in w] == ["4/35", "5/7", "6/35"]
    assert [rational(keep), rational(lose)] == ["29/49", "13/196"]
    assert [rational(address_keep), rational(address_swap)] == ["5/7", "17/70"]
    w_partial, partial, _ = direct_readout(closed_contact(3 / 4))
    assert rational(w_partial[2] - w_partial[0]) == "3/70" and rational(partial) == "37/49"
    return {
        "conserving_unitaries_checked": 64,
        "full_contact_heat_minus_zero_plus": [rational(x) for x in w],
        "full_contact_purification_optimum": rational(keep),
        "complete_swap_purification_fidelity": rational(lose),
        "same_original_address_optimal_gate_and_full_swap": [rational(address_keep), rational(address_swap)],
        "three_quarters_heat_and_fidelity": ["3/70", rational(partial)]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = check()
    path = ROOT / "independent_results.json"
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("2631 independent", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
