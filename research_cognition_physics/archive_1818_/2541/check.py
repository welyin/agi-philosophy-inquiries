"""Forward flux cone and the old partner under the two Pauli conventions."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
PAULI = [np.array(x, complex) for x in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]


def spin_map(x, weight, spin):
    return spin*x + (weight-spin)*np.trace(x)*I/2


def choi(weight, spin):
    rows = []
    for i in range(2):
        blocks = []
        for j in range(2):
            unit = np.zeros((2, 2), complex)
            unit[i, j] = 1
            blocks.append(spin_map(unit, weight, spin))
        rows.append(blocks)
    return np.block(rows)/2


def boost(u):
    g = (1-np.dot(u, u))**-0.5
    L = np.eye(4)
    L[0, 0] = g
    L[0, 1:] = L[1:, 0] = g*u
    L[1:, 1:] += g*g/(1+g)*np.outer(u, u)
    return L


def minkowski(p, q):
    return p[0]*q[0] - p[1:]@q[1:]


def packed(x):
    return [float(np.round(t, 10)) if abs(t)>1e-10 else 0.0 for t in x]


def calculate():
    inp = json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    old_pair = np.array([1, 0, 0, 1])/np.sqrt(2)
    examples = []
    for a, b in inp["trials"]:
        b = float(b)
        assert abs(b) <= min(a, 1-a)+1e-12
        raw = [choi(a, b), choi(1-a, -b)]
        signed = [choi(a, b), choi(1-a, b)]
        weights = np.array([2*abs(b), a-abs(b), 1-a-abs(b)])
        assert np.min(weights) >= -1e-12 and np.isclose(sum(weights), 1)
        raw_eig = [np.linalg.eigvalsh(c) for c in raw]
        predicted = [sorted([(w+3*k)/4]+[(w-k)/4]*3) for w, k in ((a,b),(1-a,-b))]
        assert np.allclose(raw_eig, predicted)
        if np.isclose(a, b) and a == 0.5:
            assert all(np.allclose(c, 0.5*np.outer(old_pair,old_pair)) for c in signed)
        for vector in ([1, 0, 0], [0, 1, 0], [0.6,0,0.8], [0,0,-0.4]):
            r=np.array(vector)
            currents=[np.r_[a, b*r], np.r_[1-a, -b*r]]
            for frame in ([0,0,0], [.2,.3,-.4]):
                L=boost(np.array(frame))
                transformed=[L@j for j in currents]
                assert np.allclose(sum(transformed), L[:,0])
                for j in transformed:
                    assert j[0] >= -1e-12 and minkowski(j,j)>=-1e-12
                for v in inp["v"]:
                    detector=L@boost(np.array([0,0,v]))[:,0]
                    f=minkowski(detector, transformed[0])/minkowski(detector,L[:,0])
                    assert np.isclose(f, a-v*b*r[2])
        examples.append({"a":a,"b":round(b,10),"same_pauli_choi":[packed(x) for x in raw_eig],
                         "opposite_pauli_min":packed(min(np.linalg.eigvalsh(c)) for c in signed),
                         "rest_spin_up_rates_1":packed(a-v*b for v in inp["v"]),
                         "extreme_and_trivial_mixture_weights":packed(weights)})
    return {"examples":examples,"equal_split_same_convention_max_abs_b":"1/6",
            "positive_extreme_opposite_output_signs_old_pair_return":1,
            "on_shell_forward_currents_only":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.dumps(calculate(),ensure_ascii=False,indent=2)+"\n"
    path=ROOT/"results.json"
    if args.check:
        assert path.read_text(encoding="utf-8")==data
    else:
        path.write_text(data, encoding="utf-8")
