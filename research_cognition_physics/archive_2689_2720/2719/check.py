"""Pair-specific physical receipts, finite packing budgets and support-sensitive stopping."""
import hashlib
import json
import math
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def physical_receipt(point, direction, read_phase):
    phase = np.dot(point, direction)
    carrier = np.exp(1j * np.array([phase, -phase])) / np.sqrt(2.)
    read_zero = np.array([np.exp(-1j * read_phase), 1.]) / np.sqrt(2.)
    return abs(np.vdot(read_zero, carrier))**2


def physical_grid_side(side):
    lattice = list(product(range(-side, side + 1), repeat=3))
    positions = np.array(lattice, dtype=float) * np.pi / 2.
    events = 0
    for x, y in combinations(positions, 2):
        diff = y - x
        direction = np.pi * diff / (2. * np.dot(diff, diff))
        assert np.linalg.norm(direction) <= 1. + 1.e-14
        read_phase = -2. * np.dot(x, direction)
        assert abs(physical_receipt(x, direction, read_phase) - 1.) < 1.e-12
        assert physical_receipt(y, direction, read_phase) < 1.e-20
        events += 1
    return {"sites": len(lattice), "distinct_pair_receipts": events}


def stopping_examples():
    zero, one = np.eye(2)
    plus, minus = (zero + one) / np.sqrt(2.), (zero - one) / np.sqrt(2.)
    overlap = abs(np.vdot(zero, plus))
    certify_zero = np.outer(minus, minus) / (1. + overlap)
    certify_plus = np.outer(one, one) / (1. + overlap)
    failed = np.eye(2) - certify_zero - certify_plus
    assert np.linalg.eigvalsh(failed)[0] > -1.e-13
    assert abs(plus @ certify_zero @ plus) < 1.e-13 and zero @ certify_plus @ zero == 0.
    for trial in [zero, plus]:
        assert np.isclose(trial @ failed @ trial, overlap)

    p = .8
    common_ratio = (1. - p) / p
    majority = {}
    for calls in (1, 3, 7, 15):
        error = sum(math.comb(calls, k) * p**k * (1. - p)**(calls - k)
                    for k in range(calls // 2 + 1))
        assert error >= common_ratio**calls * (1. - error) - 1.e-14
        majority[calls] = round(error, 12)
    return {"unambiguous_pair_failure_probability_per_trial": round(overlap, 12),
            "full_support_best_equal_prior_majority_errors": majority}


def rotation_witness():
    witness = np.array([.7, -.3])
    certificates = []
    for angle in (1.e-1, 1.e-2, 1.e-3, 1.e-4):
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        at = np.linalg.solve(rotation - np.eye(2), witness)
        assert np.linalg.norm(rotation @ at - at - witness) < 2.e-12
        certificates.append([angle, round(float(np.linalg.norm(at)), 6)])
    return certificates


def run():
    config = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    observations = [physical_grid_side(n) for n in config["grid_radii_in_lattice_units"]]
    contrast = 1. - 2. * config["per_endpoint_error"] - config["tail_bound"]
    budget = [{"sites": m["sites"],
               "ordinary_Bernoulli_queries_lower_bound": math.ceil((m["sites"] - 1) * contrast / 2.)}
              for m in observations]
    return {"round": 2719, "grid_receipts": observations, "finite_budget_bounds": budget,
            "support_examples": stopping_examples(),
            "small_rotation_far_away_same_translation": rotation_witness()}


if __name__ == "__main__":
    payload = json.dumps(run(), ensure_ascii=False, indent=2) + "\n"
    target = HERE / "results.json"
    if "--check" in sys.argv:
        assert payload == target.read_text(encoding="utf8")
    else:
        target.write_bytes(payload.encode("utf8"))
    print("2719 verified", hashlib.sha256(payload.encode()).hexdigest()[:12])
