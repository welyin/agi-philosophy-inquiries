"""Twenty-four states for the original 3-to-24 core and a mobile neutral marker."""
import argparse
from fractions import Fraction
from itertools import permutations
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
OLD = runpy.run_path(str(HERE.parent / "3210/check.py"))
GATES = OLD["INP"]["short_core_transfer_3_to_24"]


def geometry():
    detunings = []
    marked = []
    centers = [3, OLD["SHARED"][3, 24], 24]
    for n in range(8):
        selected = [move for i, move in enumerate(GATES) if n >> i & 1]
        s = OLD["swap"](OLD["START"], selected)
        q = OLD["charge"](s)
        detunings.append(int(OLD["bare_energy"](s) - OLD["bare_energy"](OLD["START"])))
        marked.append([int(q[v] == -2) for v in centers])
    assert centers == [3, 42, 24]
    return np.array(detunings), np.array(marked)


def paths(detunings, marked, cost):
    coefficient = Fraction(0)
    derivative = Fraction(0)
    for seq in permutations(range(5)):
        if seq.index(3) > seq.index(4):
            continue
        n = position = 0
        weight = Fraction(1)
        log_derivative = Fraction(0)
        for step in seq[:-1]:
            if step < 3:
                n ^= 1 << step
            else:
                position += 1
            unbound = int(1 - marked[n, position])
            gap = int(detunings[n]) + unbound * cost
            assert gap > 0
            weight /= gap
            log_derivative -= Fraction(unbound, gap)
        coefficient += weight
        derivative += weight * log_derivative
    return coefficient, derivative


def compute():
    detunings, marked = geometry()
    rows = []
    for cost, eta in [(2, .08), (3, .08), (4, .08)]:
        coeff, slope = paths(detunings, marked, cost)
        h = np.diag((detunings[:, None] - cost * marked).flatten().astype(float))
        for n in range(8):
            for position in range(3):
                i = 3*n + position
                for bit in range(3):
                    h[i, 3*(n ^ (1 << bit)) + position] = eta
                if position < 2:
                    h[i, i+1] = h[i+1, i] = eta
        levels, v = np.linalg.eigh(h)
        predicted_gap = 2 * float(coeff) * eta**5
        duration = np.pi / predicted_gap
        sweep = np.exp(-1j * (levels - levels[0]) * duration)
        prob = abs((v[0] * v[-1]) @ sweep)**2
        dp = marked.flatten() @ (v[:, 0]**2 - v[:, 1]**2)
        assert abs(dp / (2 * float(slope) * eta**5) - 1) < .025
        assert np.allclose(abs(v[0, :2]), abs(v[-1, :2]), atol=2e-9)
        rows.append({"U_over_Jzz": cost, "t_over_Jzz": eta, "g_over_Jzz": eta,
                     "dimensionless_path_sum": str(coeff), "dimensionless_U_derivative": str(slope),
                     "predicted_T_hbar_over_Jzz": round(duration, 4),
                     "actual_gap_divided_by_prediction": round((levels[1]-levels[0])/predicted_gap, 7),
                     "unfiltered_joint_delivery_at_predicted_T": round(float(prob), 6),
                     "binding_occupation_ground_minus_excited": round(float(dp), 10)})
    return {"original_neutral_hop": [3, 42, 24], "interleavings": 60, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = compute()
    path = HERE / "independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == out
    else:
        path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
