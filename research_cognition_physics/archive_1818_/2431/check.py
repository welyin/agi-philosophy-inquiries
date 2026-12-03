"""Enumerate original source addresses, exchange spectra and full fixed-energy shells."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from math import comb
from pathlib import Path

import numpy as np


def visible_states():
    basis=list(itertools.combinations(range(4),2))
    exchange=np.zeros((6,6))
    for i,j in itertools.combinations(range(4),2):
        for col,word in enumerate(basis):
            target=tuple(sorted(j if k==i else i if k==j else k for k in word))
            exchange[basis.index(target),col]+=1
    h=(6*np.eye(6)-exchange)/2
    ei,vec=np.linalg.eigh(h)
    energies=np.rint(ei).astype(int)
    assert np.allclose(energies,ei)
    adjacency=np.array([[int(len(set(u)^set(v))==2) for u in basis] for v in basis])
    assert np.allclose(h,(4*np.eye(6)-adjacency)/2)
    singlet=np.array([0 if len(set(pair)&{0,1})!=1 else
                      (-1)**(int(1 in pair)+int(3 in pair))/2 for pair in basis])
    assert np.allclose(h@singlet,3*singlet)
    return energies,vec,adjacency


def shell(r):
    energies,vec,adjacency=visible_states()
    e=r+3
    weights=[comb(16,e-int(k)) for k in energies]
    z=sum(weights)
    weights_by_energy=[sum(w for w,k in zip(weights,energies) if k==l) for l in (0,2,3)]
    final_energy=Fraction(sum(w*int(k) for w,k in zip(weights,energies)),z)
    gain=3-final_energy
    v=(gain-1)/6
    rho=(vec*np.array(weights)/z)@vec.T
    assert np.isclose(float(v),np.trace(rho@adjacency)/12)
    return {"r":r,"combined_energy":e,"shell_size":z,"weights_at_0_2_3":weights_by_energy,
            "heat_gain":str(gain),"pair_visibility":str(v),"shape_C":str(Fraction(5,6)+v/6)}


def compute():
    folder=Path(__file__).parent
    receipts=json.loads((folder.parent/"2421/results.json").read_text(encoding="utf-8"))
    starts=receipts["trained_and_direct_receipts"]
    cohorts={}
    for force,copies,m in [("1",3,1),("-1",105,3)]:
        left={}
        for activation,mult in [(2,2),(3,4)]:
            n=6-activation-m
            if n<1:
                continue
            count=sum(len(set(bits)&{0,1})==1 for bits in itertools.combinations(range(16),n))
            left[n-1]=left.get(n-1,0)+copies*mult*count
        total=sum(left.values())
        assert total==starts[force]["first_one"]
        v=sum(Fraction(w,total)*Fraction(shell(r)["pair_visibility"]) for r,w in left.items())
        cohorts[force]={"remaining_and_weight":left,"eligible":total,"V":str(v),
                        "V_decimal":round(float(v),10),"heat_gain":str(1+6*v),
                        "C_prediction":round(float(Fraction(5,6)+v/6),10)}
    assert Fraction(cohorts["1"]["V"])<Fraction(1,4)<Fraction(cohorts["-1"]["V"])
    return {"round":2431,"all_source_starts":receipts["denominator_all_six"],
            "subshells":[shell(r) for r in (0,1,2)],"cohorts":cohorts}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    path=Path(__file__).with_name("results.json")
    payload=(json.dumps(compute(),ensure_ascii=False,indent=2)+"\n").encode()
    if args.check or path.exists():
        assert path.read_bytes()==payload
    else:
        path.write_bytes(payload)
    print("2431 main",hashlib.sha256(payload).hexdigest()[:12])


if __name__=="__main__":
    main()
