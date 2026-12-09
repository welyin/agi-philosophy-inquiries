"""Compute flagged verification probabilities directly from subnormalized Choi states."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
Y = np.array([[0., -1j], [1j, 0.]])
Z = np.diag([1., -1.])
PAULIS = [I, X, Y, Z]
PHI = np.eye(2).reshape(-1)/math.sqrt(2)
TARGET = np.outer(PHI, PHI)
BELL = [np.kron(I, p) @ PHI for p in PAULIS]


def choi(kraus):
    vectors = [np.kron(I,k) @ PHI for k in kraus]
    return sum(np.outer(v,v.conjugate()) for v in vectors)


def test(matrix):
    s = np.trace(matrix).real
    accepted = []
    for axis in (X,Y,Z):
        good = (np.eye(4)+np.kron(axis.T,axis))/2
        accepted.append(np.trace(matrix @ good).real)
    f = (PHI @ matrix @ PHI).real
    np.testing.assert_allclose((sum(accepted)-s)/2, f, atol=4e-15)
    x, _, z = accepted
    assert max(0.,x+z-s)-1e-14 <= f <= min(x,z)+1e-14
    return np.array([s,*accepted,f])


def distance_with_erase(matrix):
    # Erasure has a positive, orthogonal failure block in the actual joint state.
    fail = 1-np.trace(matrix).real
    return (np.linalg.norm(matrix-TARGET,ord="nuc")+fail)/2


def ghz_score(sign_strings, gate):
    terms = []
    for signs in sign_strings:
        unitary = np.array([[1.]])
        for sign in signs:
            unitary = np.kron(unitary,gate if sign == 1 else gate.conj().T)
        ghz = np.zeros(len(unitary))
        ghz[[0,-1]] = 1/math.sqrt(2)
        terms.append(abs(ghz @ unitary @ ghz)**2)
    return sum(terms)/len(terms)


def evaluate():
    old = json.loads((HERE/"../../archive_2777_2786/2778/results.json").read_text(encoding="utf8"))
    s = 1-old["certified_error_upper_bound"]
    x,z = .98*s,.97*s
    endpoints = [max(0.,x+z-s),min(x,z)]
    for f in endpoints:
        bell_weights = [f,x-f,s-x-z+f,z-f]
        mat = sum(w*np.outer(b,b.conj()) for w,b in zip(bell_weights,BELL))
        measured = test(mat)
        np.testing.assert_allclose(measured[[0,1,3,4]], [s,x,z,f],atol=3e-15)
    expected = .955*s
    fitted = choi([math.sqrt(w*s)*p for w,p in zip([.955,.025,.005,.015],PAULIS)])
    np.testing.assert_allclose(test(fitted),[s,.98*s,.96*s,.97*s,expected],atol=3e-15)
    # Success depends on the input. The three basis means and Bell relation survive.
    input_filter = np.diag([1., np.exp(.37j)*math.sqrt(.32)])
    filter_scores = test(choi([input_filter]))

    p = .02
    angle = math.asin(math.sqrt(p))
    rotate = math.cos(angle)*I + 1j*math.sin(angle)*Z
    coherent = choi([math.sqrt(s)*rotate])
    stochastic = choi([math.sqrt(s*(1-p))*I,math.sqrt(s*p)*Z])
    np.testing.assert_allclose(test(coherent),test(stochastic),atol=3e-15)
    coherent_distance = distance_with_erase(coherent)
    random_distance = distance_with_erase(stochastic)
    np.testing.assert_allclose(coherent_distance,
                               (1-s+math.sqrt((1-s)**2+4*s*p))/2,atol=3e-15)
    np.testing.assert_allclose(random_distance,1-s*(1-p),atol=3e-15)
    twirled = [choi([math.sqrt(s)*q @ rotate @ q]) for q in PAULIS]
    np.testing.assert_allclose(sum(twirled)/4,stochastic,atol=1e-15)
    key_readable = sum(distance_with_erase(m) for m in twirled)/4
    np.testing.assert_allclose(key_readable,coherent_distance,atol=2e-15)
    two_all = list(itertools.product([-1,1],repeat=2))
    two_same = [u for u in two_all if u[0]==u[1]]
    four_all = list(itertools.product([-1,1],repeat=4))
    four_even = [u for u in four_all if math.prod(u)==1]
    for omit in range(4):
        assert len({u[:omit]+u[omit+1:] for u in four_even}) == 8
    double = [s**2*ghz_score(keys,rotate) for keys in [two_all,two_same]]
    four = [s**4*ghz_score(keys,rotate) for keys in [four_all,four_even]]
    nominal = old["joint_scores_by_hidden_setting"][0]["correct_wiring"]
    holdouts = [nominal**2*ghz_score(keys,rotate) for keys in [two_all,two_same]]
    holdouts += [nominal**4*ghz_score(keys,rotate) for keys in [four_all,four_even]]
    np.testing.assert_allclose(np.array(double)/s**2,[.9608,.9216],atol=2e-15)
    np.testing.assert_allclose(four[1]-four[0],s**4*math.sin(2*angle)**4/2,atol=2e-15)
    return {"s_fixture":s,"two_basis_Bell_endpoints":endpoints,"three_basis_Bell":expected,
            "input_dependent_success_scores":filter_scores.tolist(),
            "coherent_flagged_distance":coherent_distance,
            "random_flagged_distance":random_distance,"key_visible_distance":key_readable,
            "two_true_docks_and_Bell":double,"four_true_docks_and_GHZ":four,
            "joint_nominal_fresh_reuse_four_fresh_even":holdouts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    got = evaluate()
    if parser.parse_args().check:
        ref=json.loads((HERE/"independent_results.json").read_text(encoding="utf8"))
        assert got.keys()==ref.keys()
        for k in got:
            np.testing.assert_allclose(got[k],ref[k],rtol=2e-12,atol=2e-15)
        print("2902 independent Choi, flags and public-key checks passed")
    else:
        print(json.dumps(got,indent=2,allow_nan=False))
