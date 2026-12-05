"""A reversible merger of two physical routing controls and its one-use outputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def joint_control(weights, weight_of_swap, data_and_partner):
    # Axes: mixing flag, two handoff switches, preparation history,
    # original holder, receiving holder, untouched reference.
    before = np.zeros((2, 2, 2, 4, 2, 2, 2), dtype=complex)
    flags = np.sqrt([1 - weight_of_swap, weight_of_swap])
    for left in range(2):
        for right in range(2):
            h = 2 * left + right
            before[:, left, right, h, :, 0, :] = (
                flags[:, None, None] * np.sqrt(weights[left, right])
                * data_and_partner[None, :, :]
            )
    merged = before.copy()
    merged[1] = merged[1].swapaxes(0, 1).copy()
    delivered = merged.copy()
    delivered[:, 1] = delivered[:, 1].swapaxes(-2, -3).copy()
    # Handoff bit 0 keeps the unknown input with its holder.
    # Handoff bit 1 sends the same unknown input to the receiver.
    for bit in (0, 1):
        branch = delivered[:, bit]
        selected = branch[..., :, 0, :] if bit == 0 else branch[..., 0, :, :]
        cols = selected.reshape(-1, 4)
        state = cols.T @ cols.conj()
        prob = np.trace(state).real
        wanted = data_and_partner.ravel()
        assert np.allclose(state, prob * np.outer(wanted, wanted.conj()))
    recovered = delivered.copy()
    recovered[:, 1] = recovered[:, 1].swapaxes(-2, -3).copy()
    recovered[1] = recovered[1].swapaxes(0, 1).copy()
    assert np.allclose(recovered, before)
    return np.sum(abs(delivered) ** 2, axis=(0, 3, 4, 5, 6))


def independent_target(p, q):
    m = (p + q) / 2
    return np.outer([1 - m, m], [1 - m, m])


def compare_copy_outputs(p, q):
    input_pairs = np.outer([1 - p, p], [1 - q, q])
    fair_swap = (input_pairs + input_pairs.T) / 2
    optimal = np.diag(np.diag(input_pairs)).astype(float)
    optimal += (input_pairs[0, 1] + input_pairs[1, 0]) * np.array([[1, 2], [2, 1]]) / 6
    target = independent_target(p, q)
    dist = lambda law: np.sum(abs(law - target)) / 2
    m = (p + q) / 2
    assert abs(optimal[1].sum() - m) < 1e-12 and abs(optimal[:, 1].sum() - m) < 1e-12
    assert abs(dist(fair_swap) - (p-q)**2/2) < 1e-12
    assert dist(optimal) <= 1/6 + 1e-12
    return dist(fair_swap), dist(optimal)


def run():
    data = np.array([[1, 2j], [3-2j, -0.4]]) / np.sqrt(1 + 4 + 13 + 0.16)
    matrices = [
        [[0.08, 0.63], [0.19, 0.1]],
        [[0, 0.5], [0.5, 0]],
        [[0.24, 0.56], [0.06, 0.14]],
        [[0.2, 0], [0, 0.8]],
    ]
    max_residual = 0.
    for weights in map(np.array, matrices):
        p, q = weights[1].sum(), weights[:, 1].sum()
        for s in (0., .125, .375, .5, 1.):
            actual = joint_control(weights, s, data)
            expected = (1-s)*p + s*q
            max_residual = max(max_residual, abs(actual[1].sum()-expected))
            assert np.allclose(actual, (1-s)*weights + s*weights.T)
    grid = np.linspace(0, 1, 41)
    errors = [compare_copy_outputs(p, q) for p in grid for q in grid]
    left = np.array([[1., 0], [0, 0]])
    right = np.eye(2)-left
    for p in grid:
        ep = (1-p)*left + p*right
        eq = p*left + (1-p)*right
        assert np.isclose(np.linalg.norm(ep-eq, 2), abs(1-2*p))
    distances = abs(grid[:, None] - grid[None, :])
    eccentricity = distances.max(axis=1)
    assert np.allclose(eccentricity, np.maximum(grid, 1-grid))
    return {"round": 2691, "complete_handoff_and_inverse_trials": len(matrices)*5,
            "one_recipient_residual": round(float(max_residual), 12),
            "sample_grid": 41, "center_eccentricity": float(eccentricity[20]),
            "extreme_eccentricity": float(eccentricity[0]),
            "worst_joint_tv_for_fair_swap": round(float(max(e[0] for e in errors)), 12),
            "optimal_worst_tv_two_independent_outputs_with_exact_margins":
                round(float(max(e[1] for e in errors)), 12)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("results.json")
    out = (json.dumps(run(), indent=2) + "\n").encode()
    if args.check:
        assert json.loads(path.read_bytes()) == json.loads(out)
    else:
        path.write_bytes(out)
    print("2691", hashlib.sha256(path.read_bytes()).hexdigest()[:12])
