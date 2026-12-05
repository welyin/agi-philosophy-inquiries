"""Cold receipts on two six-leg singlets, finite-population purity, and reversible return."""

import argparse
import hashlib
import itertools
import json
import math
import runpy
from fractions import Fraction as F
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=3e-11, rtol=0)


def instruments():
    old = runpy.run_path(str(HERE.parent / "../archive_1818_1854/1823/check.py"))
    boundary = runpy.run_path(str(HERE.parent / "../archive_1818_1854/1823" / old["INPUTS"]["previous_boundary_code"]))
    vs = [v for pair, v in old["embed_pairs"](boundary).items() if pair[1] == 5]
    ps = [v @ v.conj().T for v in vs]
    side = np.eye(14)[:, 4::2]  # six-leg shell, cold receiver empty, basis (geometry, receiver)
    for v, p in zip(vs, ps):
        forward = old["contact"](v, math.pi / 2)
        for b, expect in [(1, p), (0, np.eye(5) - p)]:
            mask = np.diag(np.tile([1 - b, b], 7))
            operation = forward @ mask @ forward.conj().T @ side
            close(operation, side @ expect)
    return vs, ps


def audit_return(v, old_space, probe_space, equal):
    """Both outcome subspaces carry the same unknown two-dimensional factor."""
    weights = []
    identity = np.eye(5)
    for hit in (probe_space, identity - probe_space):
        received = old_space @ hit @ v
        scalar = np.trace(v.conj().T @ received) / 2
        close(received, scalar * v)
        weights.append(abs(scalar)**2)
    close(sum(weights), 1 if equal else 5 / 8)
    if not equal:
        off = (identity - old_space) @ probe_space @ v / math.sqrt(3 / 16)
        close(off.conj().T @ off, np.eye(2))
        success = 0.
        for hit in (probe_space, identity - probe_space):
            received = old_space @ hit @ off
            scalar = np.trace(v.conj().T @ received) / 2
            close(received, scalar * v)
            success += abs(scalar)**2
            leftover = (identity - old_space) @ hit @ off
            close(leftover, off * (np.trace(off.conj().T @ leftover) / 2))
        close(success, 3 / 8)


def output_rate(histogram):
    n = sum(histogram)
    same = F(sum(x * (x - 1) for x in histogram), n * (n - 1))
    cold = (11 + 9 * same) / 80
    purity = ((n - 1) * (F(10, 3) * cold - F(1, 3)) + F(1, 2)) / n
    assert purity == F(1, 8) + F(3, 8) * sum(F(x, n)**2 for x in histogram)
    return cold, purity


def calculate():
    vs, ps = instruments()
    assert len(vs) == 5
    identity = np.eye(2)
    for i, j in itertools.product(range(5), repeat=2):
        pullback = vs[i].conj().T @ ps[j] @ vs[i]
        close(pullback, identity * (1 if i == j else .25))
        audit_return(vs[i], ps[i], ps[j], i == j)
        double = sum(np.kron(vs[i].conj().T @ p @ vs[i], vs[j].conj().T @ p @ vs[j]) for p in ps) / 5
        close(double, np.eye(4) * (1 / 4 if i == j else 11 / 80))
    close(sum(ps), 2 * np.eye(5))
    shapes = {}
    for counts in [(2,2,2,2,2), (10,0,0,0,0), (4,2,2,1,1)]:
        t, purity = output_rate(counts)
        shape = sum(p * n for p, n in zip(ps, counts)) / (2 * sum(counts))
        spectrum = np.linalg.eigvalsh(shape)
        entropy = -sum(x * math.log(x) for x in spectrum if x > 1e-12)
        close(np.sum(spectrum**2), float(purity))
        deficiency = math.log(5) - entropy
        assert float(purity) - .2 - 1e-11 <= deficiency <= math.log(5 * float(purity)) + 1e-11
        shapes[str(counts)] = {"double_cold": str(t), "shape_purity": str(purity),
                               "shape_entropy": round(entropy, 10)}
    s2 = np.eye(4).reshape(2,2,2,2).transpose(0,1,3,2).reshape(4,4)
    minus = np.array([0,1,-1,0]) / math.sqrt(2)
    plus = np.array([0,1,1,0]) / math.sqrt(2)
    raw = [float(np.trace(s2) / 4), float(minus @ s2 @ minus), float(plus @ s2 @ plus)]
    close(raw, [.5,-1,1])
    failed = F(3,8) * F(5,8)**6
    both_failure = [(F(8,5)*failed - k*failed**2) for k in [F(4,5), F(3,5)]]
    return {"individual_cold": "2/5", "double_cold_same_different": ["1/4","11/80"],
            "matched_versus_independent_uniform_routes": ["1/4","4/25"],
            "closed_batch_counts": shapes,
            "raw_swap_same_route_independent_singlet_triplet": [round(x, 10) for x in raw],
            "initial_local_return_diff_route": "5/8", "retry_return_if_failed": "3/8",
            "one_not_back_after_six_retries_diff_address": str(failed),
            "either_not_back_after_six_retries_same_different_labels": [round(float(v),10) for v in both_failure],
            "visits_for_5pct_one_sided_at_midpoint_10_equal_vs_frozen": math.ceil(math.log(20)/(2*.05**2))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    path = HERE / "independent_results.json"
    if args.check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit("Cold-receipt values do not match")
    else:
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
