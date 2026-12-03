"""Exact path counts, charge-sector bound, and entangled-input branch checks."""
import argparse
import json
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np


def survivor_counts(horizon):
    alive = {0: 1}
    tail = [Fraction(1)]
    for step in range(1, horizon + 1):
        updated = {}
        for position, count in alive.items():
            for next_pos in (position - 1, position + 1):
                if next_pos < 1:
                    updated[next_pos] = updated.get(next_pos, 0) + count
        alive = updated
        tail.append(Fraction(sum(alive.values()), 2**step))
    return tail


def charge_bound(n):
    weights = [comb(n, j) for j in range(n + 1)]
    return Fraction(sum(min(a, b) for a, b in zip(weights, weights[1:])), 2**n)


def apparatus_error():
    # A mixed-Schmidt-weight input, ordered data / partner / program.
    vector = np.array([1, 2j, 3 + 2j, -0.4], complex)
    vector /= np.linalg.norm(vector)
    old_pair = vector.reshape(2, 2)
    error = 0.0
    for theta in (0.0, 0.37, 1.53, 2.8, 5.4):
        phase = np.exp(1j * theta)
        program = np.array([1, phase]) / np.sqrt(2)
        for prefix in range(-5, 1):
            current = old_pair * np.array([[1], [phase**prefix]])
            joint = current[:, :, None] * program[None, None, :]
            joint[1] = joint[1, :, ::-1].copy()  # actual CNOT on program
            for bit, increment in ((0, 1), (1, -1)):
                out = joint[:, :, bit]
                error = max(error, abs(np.linalg.norm(out)**2 - 0.5))
                target = old_pair * np.array([[1], [phase**(prefix + increment)]])
                residual = np.linalg.norm(np.sqrt(2) * out - phase**bit * target)
                error = max(error, residual)
    assert error < 1e-12
    return round(float(error), 12)


def compute():
    tail = survivor_counts(256)
    for n, prob in enumerate(tail):
        assert prob == Fraction(comb(n, n // 2), 2**n)
        assert 1 - prob == charge_bound(n)
    return {
        "round": 2686,
        "cutoffs_compared_exactly": len(tail),
        "entangled_input_max_branch_error": apparatus_error(),
        "budgets": [
            {"n": n, "best_exact_probability": round(float(1 - tail[n]), 10),
             "mean_samples_before_success_or_cutoff": round(float(sum(tail[:n])), 10)}
            for n in (0, 1, 2, 3, 16, 64, 256)
        ],
        "unbounded_protocol": {"termination_probability": 1, "uniform_prior_mean_samples": "infinite"},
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
    print("2686 verified", result["budgets"][-1])
