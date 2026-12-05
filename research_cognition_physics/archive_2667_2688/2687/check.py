"""Compile the fixed total-charge POVM, contract a program, and verify Bell steering."""
import argparse
import json
from math import comb, sqrt
from pathlib import Path

import numpy as np


def visibility(n):
    weights = np.array([comb(n, k) / 2**n for k in range(n + 1)])
    return float(np.sqrt(weights[1:] * weights[:-1]).sum())


def fixed_povm(n):
    d = n + 1
    effects = [np.zeros((2 * d, 2 * d)) for _ in range(2)]
    for bit, effect in enumerate(effects):
        effect[0, 0] = effect[-1, -1] = 0.5
        for k in range(1, n + 1):
            i, j = k, d + k - 1
            effect[i, i] = effect[j, j] = 0.5
            effect[i, j] = effect[j, i] = (-1)**bit / 2
    assert np.allclose(effects[0] + effects[1], np.eye(2 * d))
    assert min(np.linalg.eigvalsh(effects[0])) >= -1e-12
    return effects


def verify(n, theta):
    d = n + 1
    weights = np.array([comb(n, k) / 2**n for k in range(d)])
    amplitudes = np.sqrt(weights) * np.exp(1j * theta * np.arange(d))
    embed = np.kron(np.eye(2), amplitudes[:, None])
    error = 0.0
    cq_distance = 0.0
    for bit, effect in enumerate(fixed_povm(n)):
        local = embed.conj().T @ effect @ embed
        ideal_state = np.array([1, (-1)**bit * np.exp(1j * theta)]) / sqrt(2)
        ideal = np.outer(ideal_state, ideal_state.conj())
        expected = visibility(n) * ideal + (1 - visibility(n)) * np.eye(2) / 2
        error = max(error, float(np.linalg.norm(local - expected)))
        # Direct contraction of the Bell pair with the fixed joint POVM,
        # independent of the formula for the induced qubit effect.
        bell_program = np.zeros((2, 2 * d), complex)
        bell_program[0, :d] = bell_program[1, d:] = amplitudes / sqrt(2)
        remote = bell_program @ effect.T @ bell_program.conj().T
        error = max(error, float(np.linalg.norm(remote - local.T / 2)))
        cq_distance += float(np.abs(np.linalg.eigvalsh(remote - ideal.T / 2)).sum()) / 2
    assert abs(cq_distance - (1 - visibility(n)) / 2) < 1e-12
    assert error < 1e-12
    return error


def compute():
    err = max(verify(n, angle) for n in (0, 1, 2, 3, 6, 12)
              for angle in (0, 0.4, 1.71, 3.8, 6.1))
    return {
        "round": 2687, "full_matrix_angle_size_checks": 30,
        "maximum_bell_and_effect_residual": round(err, 12),
        "budgets": [
            {"n": n, "best_unambiguous_success": round(1 - comb(n, n // 2) / 2**n, 10),
             "visibility": round(visibility(n), 10),
             "worst_labelled_steering_error": round((1 - visibility(n)) / 2, 10)}
            for n in (0, 1, 2, 3, 16, 64, 256)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    result = compute()
    dest = Path(__file__).with_name("results.json")
    if checking:
        assert json.loads(dest.read_text(encoding="utf-8")) == result
    else:
        dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("2687 verified", result["budgets"][-1])
