"""Exact four-projection counting and finite work-store checks; no source fit."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

BASE=Path(__file__).resolve().parent


def multiply(a,b):
    out=defaultdict(int)
    for (i,j),v in a.items():
        for (k,l),w in b.items():
            out[i+k,j+l]+=v*w
    return {key:v for key,v in out.items() if v}


def rank(mat):
    data=[[Q(x) for x in row] for row in mat]
    row=0
    for j in range(len(data[0])):
        pivot=next((i for i in range(row,len(data)) if data[i][j]),None)
        if pivot is None: continue
        data[row],data[pivot]=data[pivot],data[row]
        scale=data[row][j]
        data[row]=[x/scale for x in data[row]]
        for i in range(len(data)):
            if i!=row and data[i][j]:
                w=data[i][j]
                data[i]=[x-w*y for x,y in zip(data[i],data[row])]
        row+=1
        if row==len(data):break
    return row


def projection_nullity(k,sym):
    pairs=[(i,j) for i in range(k+1) for j in range(k+1) if not sym or i<=j]
    coords=[(lambda i,j:i),(lambda i,j:j),(lambda i,j:i+j),(lambda i,j:i-j)]
    rows=[]
    for fun in coords:
        for col in sorted({fun(i,j) for i in range(k+1) for j in range(k+1)}):
            rows.append([int(fun(i,j)==col)+int(sym and i!=j and fun(j,i)==col)
                         for i,j in pairs])
    return len(pairs)-rank(rows)


def check_work_map(k, opposite):
    # Two photon numbers plus a ladder index 0,...,k; matched exchange blocks only.
    src={(i,j,l) for i in range(5) for j in range(5) for l in range(k+1)}
    def swap(i,j,l):
        if (i,j)==(3,3) and l<k:return (1,1,l+1)
        if (i,j)==(1,1) and l>0:return (3,3,l-1)
        return i,j,l
    def ep(i,j,l):
        return i+j+4*l, i-j if opposite else i+j+4*l
    image={swap(*state) for state in src}
    assert image==src
    for state in src:
        assert ep(*state)==ep(*swap(*state))


def run(par):
    q,variation=Q(par["q"]),Q(par["perturbation"])
    factors=[{(1,0):1,(0,0):-1},{(0,1):1,(0,0):-1},
             {(1,0):1,(0,1):-1},{(1,0):1,(0,1):-1},{(1,1):1,(0,0):-1}]
    changed={(0,0):1}
    for factor in factors:changed=multiply(changed,factor)
    p0=lambda i,j:(1-q)**2*q**(i+j)
    p=lambda i,j:p0(i,j)+variation*changed.get((i,j),0)
    assert min(p(i,j) for i,j in changed)>0
    assert all(p(i,j)==p(j,i) for i,j in changed)
    for fun in [lambda i,j:i,lambda i,j:j,lambda i,j:i+j,lambda i,j:i-j]:
        totals=defaultdict(int)
        for (i,j),v in changed.items():totals[fun(i,j)]+=v
        assert not any(totals.values())
    ranks=[{"max_count":k,"nullity":projection_nullity(k,False),
            "symmetric_nullity":projection_nullity(k,True)} for k in par["tests_max_occupation"]]
    assert [r["nullity"] for r in ranks]==[0,1,4]
    assert [r["symmetric_nullity"] for r in ranks]==[0,0,1]
    check_work_map(6,False)
    check_work_map(6,True)
    n=par["batch"]
    lower,upper=p(1,1),p(3,3)
    one=np.array([float(lower),float(1-upper-lower),float(upper)])
    bank=np.ones(1)
    for _ in range(n):bank=np.convolve(bank,one)
    mean=4*(np.arange(2*n+1)-n)@bank
    expected=4*n*(upper-lower)
    np.testing.assert_allclose(mean,float(expected),atol=2e-10)
    pos=bank[bank>0]
    entropy=-pos @ np.log(pos)
    t=-1/math.log(float(q))
    assert mean-t*math.log(2*n+1)>0
    return {"checks":"PASS","symmetric_perturbation_terms":len(changed),
            "prob_33":float(upper),"prob_11":float(lower),"reference_prob_33":float(p0(3,3)),
            "reference_prob_11":float(p0(1,1)),"rank_checks":ranks,
            "work_per_pair":float(4*(upper-lower)),"battery_mean_energy_gain":float(expected),
            "battery_entropy":round(float(entropy),9),
            "battery_free_energy_gain":round(mean-t*entropy,9),
            "certified_free_energy_lower_bound":round(mean-t*math.log(2*n+1),9)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    blob=(json.dumps(run(json.loads((BASE/"inputs.json").read_text(encoding="utf-8"))),indent=2)+"\n").encode()
    target=BASE/"results.json"
    if args.check:assert target.read_bytes()==blob
    else:
        with target.open("xb") as file:file.write(blob)
    print("2771 verified",hashlib.sha256(blob).hexdigest()[:12])
