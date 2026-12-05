"""Same-shot trine and finite calorimeter as a tagged channel witness."""

import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1])
PAULI = (I, X, Y, Z)
RAYS = [np.outer(v, v) for v in ((1, 0), (.5, math.sqrt(.75)), (.5, -math.sqrt(.75)))]
THERMAL_BINS = np.arange(-2, 2)


def tidy(value):
    return (np.round(np.asarray(value, dtype=float), 10) + 0.).tolist()


def heat_kernel():
    old = runpy.run_path(str(HERE.parent / "../archive_1818_1854/1847" / "check.py"))
    gate = old["energy_gate"](5)
    h = old["H"]
    weights = np.array([9, 3, 3, 1]) / 16
    rows = np.zeros((2, 4))
    for error in (0, 1):
        for initial, weight in enumerate(weights):
            index = np.ravel_multi_index((error, initial, 2), (4, 4, 5))
            copy, final, height = np.unravel_index(gate[:, index].argmax(), (4, 4, 5))
            heat = h[final] - h[initial]
            assert copy == initial and heat == 2 - height
            rows[error, heat+2] += weight
    assert np.allclose(16*rows, [[1, 6, 9, 0], [0, 1, 6, 9]])
    return rows


def pauli_channel(weights):
    return [math.sqrt(p)*u for p, u in zip(weights, PAULI) if p]


def read_channel(kraus):
    def output(rho):
        return sum(k @ rho @ k.conj().T for k in kraus)

    assert np.allclose(sum(k.conj().T @ k for k in kraus), I)
    table = np.array([[2*np.trace(b @ output(a)).real/3 for b in RAYS] for a in RAYS])
    a = np.trace(table)/3
    v = 0.
    for sign in (-1, 1):
        p = (I + sign*Y)/2
        v += np.trace(p @ output(p)).real/2
    bell = np.array([sum(abs(np.trace(u @ k))**2 for k in kraus)/4 for u in PAULI])
    contrast = 3*a-1
    assert np.isclose(contrast, bell[0]-bell[2])
    assert np.isclose(v, bell[0]+bell[2])
    return table, np.array([a, v, bell[0], bell[2]])


def compare(conditional_channels, kernel):
    probabilities = [.75, .25]
    table = np.zeros((3, 3))
    joint = np.zeros((4, 2))
    conditional = []
    for error, (weight, channel) in enumerate(zip(probabilities, conditional_channels)):
        trine, stats = read_channel(channel)
        conditional.append(stats)
        table += weight*trine
        a = stats[0]
        joint += weight*np.outer(kernel[error], [1-a, a])
    stats = probabilities @ np.array(conditional)
    tagged = probabilities[0]*conditional[0][2]+probabilities[1]*conditional[1][3]
    score = sum(-2*q*(3*c-1)*joint[i,c] for i,q in enumerate(THERMAL_BINS) for c in (0,1))
    assert np.isclose(score, sum(w*(-1)**x*(3*row[0]-1)
                                  for x,(w,row) in enumerate(zip(probabilities, conditional))))
    assert score <= tagged+1e-12
    assert np.isclose(joint[0,1]/sum(joint[0]), conditional[0][0])
    assert np.isclose(joint[-1,1]/sum(joint[-1]), conditional[1][0])
    return {"trine_table": tidy(table), "marginal_heat": tidy(joint.sum(axis=1)),
            "joint_heat_and_miss_hit": tidy(joint), "heat_trine_witness": tidy(score),
            "actual_Bell_return": tidy(stats[2]), "tagged_Bell_correctness": tidy(tagged),
            "same_sign_Y_holdout": tidy(stats[1])}


def calculate():
    kernel = heat_kernel()
    ideal = [[I], [Y]]
    sharp_lower = [pauli_channel([.5, .25, 0, .25]) for _ in range(2)]
    # At entry and exit rotate Y into X or Z, irrespective of the routing error.
    # The following random Y at exit is independently prepared.
    wrong_axes = []
    for error in (0, 1):
        wrong_axes.append([math.sqrt(p/2) * tail @ (axis if error else I)
                           for axis in (X, Z) for tail, p in ((I, 5/6), (Y, 1/6))])
    reports = {label: compare(channels, kernel) for label, channels in
               (("registered", ideal), ("classical_records_marginal_lower", sharp_lower),
                ("independent_axes_and_tail", wrong_axes))}
    first = reports["registered"]
    for record in reports.values():
        assert np.allclose(first["trine_table"], record["trine_table"])
        assert np.allclose(first["marginal_heat"], record["marginal_heat"])
    # The trace identities need neither a Pauli nor a unital channel.
    gamma = .27
    read_channel([np.diag([1., math.sqrt(1-gamma)]),
                  np.array([[0., math.sqrt(gamma)], [0., 0.]])])
    angle = .39
    coherent = math.cos(angle)*I+1j*math.sin(angle)*(X+2*Y+3*Z)/math.sqrt(14)
    read_channel([coherent])
    return {"heat_by_sealed_error": tidy(kernel), "candidates": reports,
            "illustrative_iid_95pct_witness_lower_if_observed_mean_1_N65536":
                tidy(1 - math.sqrt(72*math.log(20)/65536))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2) + "\n").encode()
    path = HERE / "independent_results.json"
    if args.check:
        if data != path.read_bytes():
            raise SystemExit("2001 independent results differ")
    else:
        path.write_bytes(data)
    print("2001 independent", hashlib.sha256(data).hexdigest()[:12])
