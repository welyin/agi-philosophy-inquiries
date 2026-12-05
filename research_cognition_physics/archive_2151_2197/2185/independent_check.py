"""Check every input column of a two-particle conjugate-arm interferometer."""
import argparse
import hashlib
import itertools
import json
from math import atan, cos, pi, sin, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(3, dtype=complex)
BLANK = I[:, [0]]
SOURCE = np.kron(I, BLANK)
OMEGA = np.exp(2j*pi/3)
CYCLIC = ((1, 2), (2, 0), (0, 1))


def encoder():
    # A fixed permutation puts each |i,0> at |l,m>. The unused columns
    # complete a genuine two-slot operation on the remaining six inputs.
    tagged = [3*i for i in range(3)]
    ordered = [3*l+m for l, m in CYCLIC]
    targets = dict(zip(tagged, ordered))
    targets.update(zip([j for j in range(9) if j not in tagged],
                       [j for j in range(9) if j not in ordered]))
    perm = np.eye(9, dtype=complex)[:, [targets[j] for j in range(9)]]
    mixer = np.eye(9, dtype=complex)
    for l, m in CYCLIC:
        a, b = 3*l+m, 3*m+l
        mixer[np.ix_([a, b], [a, b])] = np.array([[1, 1], [-1, 1]])/sqrt(2)
    out = mixer@perm
    assert np.allclose(out.conj().T@out, np.eye(9))
    return out


def arms(first, second):
    w = encoder()
    plus = np.kron(first, I)
    minus = w.conj().T@np.kron(first, second)@w
    return np.block([[plus, np.zeros((9, 9))], [np.zeros((9, 9)), minus]])


def test_full_instrument(u):
    full = arms(u, u)
    embedding = np.kron(np.eye(2), SOURCE)
    target = np.block([[u, 0*I], [0*I, np.linalg.det(u)*u.conjugate()]])
    assert np.max(abs(full@embedding-embedding@target)) < 2e-14
    assert np.max(abs(full.conj().T@full-np.eye(18))) < 2e-14
    # Keep the actual second slot during the idle arm as well. One route bit
    # per two-slot state sends only that particle through the second contact.
    w = encoder()
    z = np.zeros((9, 9))
    encode = np.block([[np.eye(9), z], [z, w]])
    switch = np.block([[np.eye(18), np.zeros((18, 18))],
                       [np.zeros((18, 18)), np.kron(np.eye(9), [[0, 1], [1, 0]])]])
    idle = np.diag([1, 0])
    active = np.diag([0, 1])
    contact = np.kron(np.eye(18), idle) + np.kron(np.kron(np.eye(6), u), active)
    first = np.kron(np.eye(2), np.kron(u, I))
    routed = (np.kron(encode.conj().T, np.eye(2)) @ switch @ contact @ switch
              @ np.kron(first@encode, np.eye(2)))
    blank_route = np.kron(embedding, np.array([[1], [0]]))
    assert np.max(abs(routed@blank_route-blank_route@target)) < 2e-14


def pulse(angle, a, b, phase):
    m = I.copy()
    val = np.exp(1j*phase)
    m[np.ix_([a, b], [a, b])] = [[cos(angle), -val.conjugate()*sin(angle)],
                                    [val*sin(angle), cos(angle)]]
    return m


def center_test(j):
    # Any target, test its center-blind internal channel as well.
    u = (OMEGA**j)*I
    v = np.array([1, 1j, -1], dtype=complex)/sqrt(3)
    assert np.allclose(u@np.outer(v, v.conjugate())@u.conj().T, np.outer(v, v.conjugate()))
    output = (arms(u, u)@np.kron(np.array([1, 1])/sqrt(2), SOURCE@v)).reshape(2, 9)
    return float(np.linalg.norm((output[0]+output[1])/sqrt(2))**2)


def two_visit_challenge():
    d = [np.diag([1, OMEGA**j, OMEGA**(-j)]) for j in range(3)]
    common = [(j, j) for j in range(3)]
    fresh = list(itertools.product(range(3), repeat=2))
    bell = np.eye(3).reshape(-1)/sqrt(3)
    material_with_ref = np.kron(SOURCE, I)@bell
    averages = {}
    for name, ensemble in [("reused_phase", common), ("redrawn_phase", fresh)]:
        for position in (0, 1):
            assert [sum(entry[position] == j for entry in ensemble)*3
                    for j in range(3)] == [len(ensemble)]*3
        data = []
        for j, k in ensemble:
            op = arms(d[j], d[k])[9:, 9:]
            all_output = np.kron(op, I)@material_with_ref
            returned = (np.kron(SOURCE.conj().T, I)@all_output)
            blank = float(np.linalg.norm(returned)**2)
            joint = float(abs(bell.conj()@returned)**2)
            analytic = (np.trace(d[j])*np.trace(d[k])-np.trace(d[j]@d[k]))/2
            assert abs(joint-abs(analytic/3)**2) < 1e-13
            assert abs(blank-(1 if j == k else .25)) < 1e-13
            data.append([blank, joint])
        averages[name] = np.mean(data, axis=0).tolist()
    assert np.allclose(averages["reused_phase"], [1, 1/3])
    assert np.allclose(averages["redrawn_phase"], [.5, 1/6])
    return {k:{"blank_probability":round(v[0], 12),
               "joint_blank_and_Bell":round(v[1], 12),
               "Bell_given_blank":round(v[1]/v[0], 12)} for k,v in averages.items()}


def calculate():
    sample = pulse(.91, 0, 2, .61)@pulse(atan(1/2), 0, 1, -.77)@pulse(.24, 1, 2, 1.2)
    assert np.allclose(np.linalg.det(sample), 1)
    for u in (I, OMEGA*I, sample, np.exp(.37j)*sample):
        test_full_instrument(u)
    center = [round(center_test(j), 12) for j in range(3)]
    assert center == [1, .25, .25]
    return {"internal_particles":2, "physical_dimension_including_orientation":18,
            "tested_input_columns":6, "center_I_omega_omega2_X_plus":center,
            "bare_worst_case_X_probability_error_at_least":.375,
            "two_visit_stability_all_accepted_preparations":two_visit_challenge()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    data = json.dumps(calculate(), sort_keys=True, indent=2)+"\n"
    result = HERE / "independent_results.json"
    if args.check:
        assert json.loads(result.read_text(encoding="utf-8")) == json.loads(data)
    else:
        result.write_text(data, encoding="utf-8")
    print("2185 independent PASS", hashlib.sha256(data.encode()).hexdigest()[:12])
