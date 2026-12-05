"""Count real transverse cells and independently calculate the directed source menu."""
import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def cells(bits, u):
    i, j, k = bits
    a, b, c = 1+i, 1+j, 2+k*u
    # x+y on the grid diagonal. At rational stop settings every elementary triangle
    # is wholly inside or outside each shutter, apart from edges of zero area.
    n = u.denominator
    per_side = 2*n
    inside = 0
    for x in range(per_side):
        for y in range(per_side):
            for sign in (1, 2):
                xc, yc = F(3*x+sign,3*n), F(3*y+sign,3*n)
                inside += int(xc <= a and yc <= b and xc+yc <= c)
    return F(inside, 2*n*n)


def source_check(words):
    theta = np.linspace(0,np.pi/2,13)
    q = []
    for bits in words:
        # t-th time-slice, local in/out slots, same coherent transport on both labels.
        source = []
        for angle in theta:
            endpoints = [np.cos(angle), -1j*np.sin(angle)]
            moved = []
            for symbol in bits:
                badge = np.eye(2)[symbol]
                state = np.kron(endpoints,badge)
                moved.append(float(np.vdot(state[2:],state[2:]).real))
            source.append(moved)
        q.append(source)
    q = np.array(q)
    assert np.max(np.ptp(q,axis=0)) < 1e-13
    t = np.arange(len(theta)-1)[:,None]
    precalibrated_weights = (1+t/12) * np.array([[1,3,2]])
    weighted = (np.diff(q,axis=1)*precalibrated_weights).sum(axis=(1,2))
    assert np.ptp(weighted) < 1e-13
    return round(float(weighted[0]),9)


def run():
    spec = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8"))
    bits = list(itertools.product([0,1],repeat=3))
    signs = np.array([(-1)**sum(w) for w in bits])
    marginals = []
    for pair in itertools.combinations(range(3),2):
        for values in itertools.product([0,1],repeat=2):
            marginals.append([int(tuple(w[k] for k in pair)==values) for w in bits])
    obs = np.array(marginals)
    assert np.linalg.matrix_rank(obs)==7 and not np.any(obs@signs)
    sweep = []
    for setting in spec["diagonal_stop_offsets"]:
        u = F(setting)
        table = [cells(v,u) for v in bits]
        for (i,j,k),actual in zip(bits,table):
            a,b,c = 1+i,1+j,2+k*u
            sq=lambda f:max(0,f)**2
            assert actual == (sq(c)-sq(c-a)-sq(c-b)+sq(c-a-b))/2
        sums=[sum(val for val,word in zip(table,bits) if sum(word)%2==p)/4 for p in (0,1)]
        assert sums[1]-sums[0]==max(F(0),u)**2/8
        data={"offset":str(u),"even_and_odd_mean_areas":[str(v) for v in sums],
              "separation":str(sums[1]-sums[0])}
        if u==1:
            data["observed_areas_in_word_order"]=[str(v) for v in table]
            supp=set(table)
            dists=[[sum(1 for a,w in zip(table,bits) if a==v and sum(w)%2==p)/4
                    for v in sorted(supp)] for p in (0,1)]
            tv=sum(abs(a-b) for a,b in zip(*dists))/2
            assert tv==.75
            data["one_full_face_optimal_equal_prior_classification"]=(1+tv)/2
        sweep.append(data)
    return {"round":2738,"rank_of_all_2_shutter_statistics":int(np.linalg.matrix_rank(obs)),
            "common_weighted_source_in_gap_units":source_check(bits),"shutter_sweep":sweep}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),indent=2)+"\n").encode()
    dest=Path(__file__).with_name("results.json")
    if args.check:
        assert payload==dest.read_bytes()
    else:
        dest.write_bytes(payload)
    print("2738 verified",hashlib.sha256(payload).hexdigest()[:12])


if __name__=="__main__":
    main()
