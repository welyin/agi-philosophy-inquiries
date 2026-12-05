"""Round 2000. Public trine page and untouched-partner return on the same channel."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1])
BELL = np.array([1, 0, 0, 1], dtype=complex) / math.sqrt(2)
TRINE = [np.array(x) for x in [(1, 0), (.5, math.sqrt(.75)), (.5, -math.sqrt(.75))]]


def projector(vector):
    return np.outer(vector, vector.conj())


def show(value):
    return round(float(value), 10) + 0.0


def routing(erasure_flag, q):
    # y = 2 is an actual loss notice available by deadline. With the flag
    # hidden only a fair substitute bit arrives on a missed transmission.
    if erasure_flag:
        return np.array([[q, 0, 1-q], [0, q, 1-q]], dtype=float)
    flip = (1-q) / 2
    return np.array([[1-flip, flip], [flip, 1-flip]], dtype=float)


def experiment(erasure_flag, q, sharpness):
    wire = routing(erasure_flag, q)
    assert np.allclose(wire.sum(axis=1), 1)
    assert math.isclose(sum(abs(wire[0] - wire[1])) / 2, q)
    public_choi = [np.zeros((4, 4), dtype=complex) for _ in TRINE]
    effects = [np.zeros((2, 2), dtype=complex) for _ in TRINE]
    # Three actual right-hand first-window results on a retained left lineage.
    birth = np.array([[1, 0], [0, -1], [0, 1], [1, 0]], dtype=complex) / math.sqrt(2)
    first_window = [birth.reshape(2, 2, 2)[:, bit, :] for bit in (0, 1)]
    for words in itertools.product(range(2), repeat=3):
        original = I.copy()
        for bit in words:
            original = first_window[bit] @ original
        parity = sum(words) % 2
        for y, prob in enumerate(wire[parity]):
            if prob == 0:
                continue
            guess = int(wire[1, y] > wire[0, y])
            frame = Y if guess else I
            s = 0 if y == 2 else sharpness
            for i, v in enumerate(TRINE):
                p = projector(v)
                readout = (math.sqrt((1+s)/3)*p + math.sqrt((1-s)/3)*(I-p))
                branch = math.sqrt(prob) * readout @ frame @ original
                effects[i] += branch.conj().T @ branch
                public_choi[i] += projector(np.kron(branch, I) @ BELL)
    choi = sum(public_choi)
    assert np.allclose(sum(effects), I)
    forbidden = sum(np.trace((I-projector(v)) @ e).real
                    for v, e in zip(TRINE, effects)) / 3
    positive = sum(np.trace(projector(v) @ e).real for v, e in zip(TRINE, effects)) / 3
    assert math.isclose(forbidden, (1-q*sharpness)/3)
    bell = np.column_stack([np.kron(g, I) @ BELL for g in (I, X, Y, Z)])
    resolved = bell.conj().T @ choi @ bell
    assert np.allclose(resolved, np.diag(np.diag(resolved)))
    fidelity = resolved[0, 0].real
    root = math.sqrt(1-sharpness**2)
    expected = (1+q*root)/2 if erasure_flag else (1+q)*(1+root)/4
    assert math.isclose(fidelity, expected)
    return {"forbidden_on_perpendicular": show(forbidden), "identified_on_ray": show(positive),
            "Bell_return": show(fidelity), "Bell_probabilities_I_X_Y_Z":
                [show(p.real) for p in np.diag(resolved)]}


def calculate():
    q = .5
    points = {}
    for sharpness in (0, .6, 1):
        flag = experiment(True, q, sharpness)
        hidden = experiment(False, q, sharpness)
        points[str(sharpness)] = {"announced_loss": flag, "unannounced_fair_substitute": hidden}
    counts = 240000
    tolerance = math.sqrt(math.log(40) / (2 * counts))
    eup = 1/6+tolerance
    s_floor = (1-3*eup)/q
    fidelity_upper = (1+q)*(1+math.sqrt(1-s_floor**2))/4
    flower = .5-tolerance
    assert flower > fidelity_upper
    return {"parity_defining_three_actual_births": True, "notification_total_variation": q,
            "matched_marginal_tasks_and_joint_holdout": points,
            "illustrative_finite_design_q_known": {"per_test_count": counts,
                "two_one_sided_joint_confidence": .95, "Hoeffding_one_sided_radius": show(tolerance),
                "upper_forbidden": show(eup), "lower_Bell_return": show(flower),
                "unannounced_optimum_upper": show(fidelity_upper)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = (json.dumps(calculate(), indent=2) + "\n").encode()
    path = HERE / "independent_results.json"
    if args.check:
        if path.read_bytes() != report:
            raise SystemExit("2000 independent results differ")
    else:
        path.write_bytes(report)
    print("2000 independent", hashlib.sha256(report).hexdigest()[:12])
