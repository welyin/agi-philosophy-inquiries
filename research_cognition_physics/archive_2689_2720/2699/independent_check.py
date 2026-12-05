"""Test full address mixing and a coherent payload witness for ticket leakage."""

import argparse
import itertools
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


def rotations():
    for permutation in itertools.permutations(range(3)):
        perm = np.eye(3)[:, permutation]
        for signs in itertools.product([-1, 1], repeat=3):
            rotation = perm @ np.diag(signs)
            if np.linalg.det(rotation) > 0:
                lift = np.eye(4)
                lift[1:, 1:] = rotation
                yield lift


def apply_reader(tickets, q, leak):
    # j=0 is the singlet. j=z is a single fixed triplet component.
    # Record the selected flag and apply Z only on that branch to an external Bell cargo.
    pos = np.array([1, 0, 0, 1]) / np.sqrt(2)
    neg = np.array([1, 0, 0, -1]) / np.sqrt(2)
    projected = np.zeros((4, 4))
    joint = np.zeros((4, 4))
    for word in tickets:
        after = word @ q
        projected += np.outer(after, after) / len(tickets)
        read = word.T @ after if leak else after
        p = read[3]**2
        joint += (p * np.outer(neg, neg) + (1 - p) * np.outer(pos, pos)) / len(tickets)
    return projected, float(neg @ joint @ neg)


def verify():
    tickets = list(rotations())
    assert len(tickets) == 24
    c, r = Fraction(3, 5), Fraction(4, 5)
    expected = np.diag([float(c*c), *([float(r*r/3)] * 3)])
    rows = []
    for label, axis in [("x", [1, 0, 0]), ("z", [0, 0, 1])]:
        q = np.array([float(c), *(float(r) * np.array(axis))])
        reduced, hidden = apply_reader(tickets, q, False)
        _, leaked = apply_reader(tickets, q, True)
        assert np.allclose(reduced, expected, rtol=0, atol=1e-14)
        predicted = r*r if label == "z" else Fraction(0)
        assert abs(hidden - float(r*r/3)) < 2e-14
        assert abs(leaked - float(predicted)) < 2e-14
        rows.append({"relative_axis": label, "bell_phase_flip_ticket_hidden": str(r*r/3),
                     "bell_phase_flip_ticket_visible": str(predicted)})
    singular = np.array([1, 0, 0, 0])
    triplet_z = np.array([0, 0, 0, 1])
    controls = []
    for leak in [False, True]:
        _, p0 = apply_reader(tickets, singular, leak)
        _, p1 = apply_reader(tickets, triplet_z, leak)
        controls.append([str(Fraction(p0).limit_denominator(100)),
                         str(Fraction(p1).limit_denominator(100))])
    assert controls == [["0", "1/3"], ["0", "1"]]
    return {"round": 2699, "group_order": len(tickets), "singlet_weight": str(c*c),
            "controls_hidden_then_visible": controls, "experiments": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = Path(__file__).with_name("independent_results.json")
    report = verify()
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == report
    else:
        target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("2699 independent checks passed")
