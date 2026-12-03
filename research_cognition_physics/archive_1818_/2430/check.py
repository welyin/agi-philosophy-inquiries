"""Check a sequential charge-preserving source against collective correlations and real spin data."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from math import asin, comb, pi, sin, sqrt
from pathlib import Path

import numpy as np


def prepare(n,q):
    branches={((),q):1.}
    for left in range(n,0,-1):
        new={}
        for (prefix,remaining),amplitude in branches.items():
            if left>remaining:
                new[(prefix+(0,),remaining)]=amplitude*sqrt((left-remaining)/left)
            if remaining:
                new[(prefix+(1,),remaining-1)]=amplitude*sqrt(remaining/left)
        branches=new
    assert all(remaining==0 for _,remaining in branches)
    return {bits:amp for (bits,_),amp in branches.items()}


def verify(n,q):
    state=prepare(n,q)
    basis=list(state)
    lookup={bits:i for i,bits in enumerate(basis)}
    adjacency=np.zeros((len(basis),len(basis)))
    for t,bits in enumerate(basis):
        for i,j in itertools.permutations(range(n),2):
            if bits[i]==0 and bits[j]==1:
                target=list(bits)
                target[i],target[j]=1,0
                adjacency[t,lookup[tuple(target)]]=1
    amp=np.array([state[k] for k in basis])
    degree=q*(n-q)
    assert len(basis)==comb(n,q) and np.allclose(amp,1/sqrt(len(basis)))
    assert np.all(adjacency.sum(axis=0)==degree) and np.allclose(adjacency@amp,degree*amp)
    assert abs(np.linalg.eigvalsh(adjacency)[-1]-degree)<1e-11
    mixed=sum(value**2 for bits,value in state.items() if sum(bits[:2])==1)
    vis=Fraction(degree,n*(n-1))
    assert np.isclose(mixed,float(2*vis))
    return {"n":n,"q":q,"pair_visibility":str(vis),"mean_C":str(Fraction(5,6)+vis/6),
            "two_holders_heralded_Bell":str(2*vis)}


def compute():
    here=Path(__file__).parent
    config=json.loads((here/"inputs.json").read_text(encoding="utf-8"))
    empirical=[]
    half_width=2*asin(3*config["epsilon"])
    for row in config["measured"]:
        n=row["n"]
        ws=row["biseparable_ceiling"]-row["ceiling_minus_measured"]
        v=(ws-n/2)/(n*(n-1))
        err=row["uncertainty"]/(n*(n-1))
        empirical.append({"n":n,"W_rounded":round(ws,6),"V":round(v,9),
                          "sigma_V":round(err,9),"predicted_C":round(5/6+v/6,9),
                          "sigma_C":round(err/6,9),
                          "predicted_pass":round((half_width+2*v*sin(half_width))/pi,9)})
    paid=json.loads((here.parent/"2421/results.json").read_text(encoding="utf-8"))
    p=Fraction(paid["trained_and_direct_receipts"]["1"]["both_one"],paid["denominator_all_six"])
    witnesses=[verify(n,q) for n,q in [(2,1),(3,1),(4,2),(5,2),(6,3),(7,3),(8,4)]]
    return {"round":2430,"conditional_source_checks":witnesses,
            "six_three_herald_and_double_payment_if_independent":str(p*Fraction(3,5)),
            "empirical_translation":empirical}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=Path(__file__).with_name("results.json")
    data=(json.dumps(compute(),indent=2,ensure_ascii=False)+"\n").encode()
    if args.check or path.exists():
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)
    print("2430 main",hashlib.sha256(data).hexdigest()[:12])


if __name__=="__main__":
    main()
