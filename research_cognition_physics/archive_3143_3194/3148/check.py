"""Charged commuting wire interactions; held-out fractional edge heat flow."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def wire_edge(p, sign, wire_count):
    identity = np.eye(p, dtype=int)
    k = 2 * np.ones((p, p), dtype=int) + sign * identity
    a, b = (k + identity) // 2, (k - identity) // 2
    right, left = np.column_stack((a, b)), np.column_stack((b, a))
    metric = np.diag(np.tile([1] * p + [-1] * p, wire_count))
    total = 2 * p * wire_count
    locks = np.zeros(((wire_count - 1) * p, total), dtype=int)
    for j in range(wire_count - 1):
        rows = slice(j * p, (j + 1) * p)
        locks[rows, 2*p*j:2*p*(j+1)] = right
        locks[rows, 2*p*(j+1):2*p*(j+2)] = left
    edges = np.zeros((2*p, total), dtype=int)
    edges[:p, :2*p], edges[p:, -2*p:] = left, right
    assert not np.any(locks @ metric @ locks.T)
    assert not np.any(locks @ metric @ np.ones(total, dtype=int))
    assert not np.any(locks @ metric @ edges.T)
    edge_form = edges @ metric @ edges.T
    assert np.array_equal(edge_form[:p, :p], -k)
    assert np.array_equal(edge_form[p:, p:], k)
    rank = int(np.linalg.matrix_rank(locks))
    assert total - 2*rank == 2*p
    eigen = np.linalg.eigvalsh(k)
    charge = Fraction(float(np.ones(p) @ np.linalg.solve(k, np.ones(p)))).limit_denominator()
    return {"charge": str(charge), "down": int(sum(eigen > 0)), "up": int(sum(eigen < 0)),
            "locks_rank": rank, "ungapped_chiral_fields_two_edges": total - 2*rank}


def hole_conjugate(p):
    # Filled integer branch and reversed p-component particle branch.
    old = np.zeros((p+1, p+1), dtype=int)
    old[0, 0] = 1
    old[1:, 1:] = -2*np.ones((p, p), dtype=int) - np.eye(p, dtype=int)
    change = np.eye(p+1, dtype=int)
    change[0, 1:], change[1:, 1:] = 2, -np.eye(p, dtype=int)
    assert abs(round(np.linalg.det(change))) == 1
    assert np.array_equal(change.T @ np.ones(p+1, dtype=int), np.ones(p+1, dtype=int))
    assert np.array_equal(change.T @ old @ change, 2*np.ones_like(old) - np.eye(p+1, dtype=int))
    return change.tolist()


def transfer_two_branches(exchange):
    r = math.exp(-exchange/2)
    return (2+r)/(2-r)


def compute(f):
    edges = [wire_edge(p, sign, f["wire_count"]) for p, sign in ((1,1),(2,1),(2,-1),(3,-1))]
    cold = f["published_20mK_slopes"]
    # Common heat gain per chiral boson from 1/3. No 2/3 or 3/5 calibration.
    gain = cold["1/3"]
    particle = cold["2/5"]
    held = {
        "2/3": {"low_pred": 2*gain, "low_measured": cold["2/3"]},
        "3/5": {"low_pred": gain + particle, "low_measured": cold["3/5"],
                "equilibrated_pred": abs(gain-particle),
                "published_high_approx": f["published_approx_hot"]["3/5"]},
    }
    g2 = f["published_approx_hot"]["2/3"]
    exchange = 2 / g2 - 1
    return {
        "wire_edges": edges, "particle_hole_maps": [hole_conjugate(p) for p in (1,2)],
        "heldout": held,
        "approximately_60mK_from_rounded_report": {
            "two_thirds_inferred_total_exchange": exchange,
            "two_thirds_pred_twice_same_length": 2/(1+2*exchange),
            "three_fifths_pred_equal_total_exchange": transfer_two_branches(exchange),
            "three_fifths_pred_equal_exchange_per_branch_pair": transfer_two_branches(2*exchange),
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    check = cli.parse_args().check
    result = compute(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    path = HERE/"results.json"
    if check:
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise SystemExit("3148 results differ")
        print("3148 OK")
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
