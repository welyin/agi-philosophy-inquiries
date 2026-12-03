"""Exact number-mixture bounds for a three-quantum budget and a blind optical receiver."""
import argparse
import hashlib
import itertools
import json
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ETA = Q(729,1000)


def click(weights):
    return sum(p*(1-(1-ETA)**n) for n,p in enumerate(weights))


def coincidence(n,a,b):
    return 1-(1-a)**n-(1-b)**n+(1-a-b)**n


def vertices(second_moment=None):
    rows = [[1]*4,list(range(4))]
    target = [1.,1.]
    if second_moment is not None:
        rows.append([0,0,1,3])
        target.append(float(second_moment))
    matrix = np.array(rows,dtype=float)
    values=[]
    for idx in itertools.combinations(range(4),len(rows)):
        part=matrix[:,idx]
        if np.linalg.matrix_rank(part)<len(rows):
            continue
        weights=np.linalg.solve(part,target)
        if min(weights)>=-1e-12:
            values.append(sum(w*(1-float(1-ETA)**n) for w,n in zip(weights,idx)))
    return (min(values),max(values))


def compute():
    floor,ceiling = Q(27,100),Q(32,100)
    assert 3*ceiling<=1<4*floor
    low = click([Q(2,3),0,0,Q(1,3)])
    high = click([0,1,0,0])
    assert (low,high)==((1-(1-ETA)**3)/3,ETA)
    assert np.allclose(vertices(),[float(low),float(high)])
    b=Q(3,5)
    bounds = [max(0,(2*b-1)/3), min(b/3,b)]
    with_pair = []
    for x in bounds:
        weights=[b-x,1-2*b+3*x,b-3*x,x]
        assert sum(weights)==1 and min(weights)>=0
        assert sum(n*w for n,w in enumerate(weights))==1
        assert weights[2]+3*weights[3]==b
        assert click(weights)==ETA-ETA**2*b+ETA**3*x
        with_pair.append(click(weights))
    assert np.allclose(vertices(b), [float(p) for p in with_pair])
    # Compare two source wirings using the same unbalanced analyzer.
    compare = {}
    for travel in (Q(1),ETA):
        a,bplus = travel*Q(3,4), travel*Q(1,8)
        aminus,bminus = travel*Q(1,4), travel*Q(3,8)
        differences = [(coincidence(n,aminus,bminus)-coincidence(n,a,bplus))/2 for n in range(4)]
        assert differences==[0,0,0,Q(9,256)*travel**3]
        compare[str(travel)] = round(float(differences[-1]),12)
    return {"round":2451,"max_photons":3,
            "mean_photons":1,"eta":float(ETA),
            "dual_click_wiring_difference_per_P_three":compare,
            "click_interval_given_mean":[round(float(p),12) for p in (low,high)],
            "factorial_pair_mean":float(b),"click_interval_given_pair":[round(float(p),12) for p in with_pair],
            "dark_click_interval_independent_signs":[round(float(p/2),12) for p in (low,high)],
            "p_three_given_pair":[round(float(p),12) for p in bounds]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    arg=parser.parse_args()
    result=compute()
    path=HERE/"budget_results.json"
    if arg.check or path.exists():
        assert json.loads(path.read_bytes())==result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2451 budget",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
