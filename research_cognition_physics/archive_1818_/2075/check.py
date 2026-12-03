"""Lowest singlet-coupled line in each measured SU(3) angular sector."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def dim(p,q):
    return (p+1)*(q+1)*(p+q+2)//2


def casimir(p,q):
    return Fraction(p*p+q*q+p*q+3*(p+q),3)


def fundamental_product(p,q):
    return [(a,b) for a,b in [(p+1,q),(p-1,q+1),(p,q-1)] if min(a,b)>=0]


def line(sector,b_over_g,gamma):
    labels=fundamental_product(*sector)
    w=[Fraction(dim(*mu),3*dim(*sector)) for mu in labels]
    c=[casimir(*mu) for mu in labels]
    assert sum(w)==1 and sum(x*y for x,y in zip(c,w))==casimir(*sector)+Fraction(4,3)
    weights=np.array(w,dtype=float)
    poles=b_over_g*np.array([float(x)+gamma*float(x*(x-3)) for x in c])
    vec=np.sqrt(weights)
    vals,states=np.linalg.eigh(np.diag(poles)-np.outer(vec,vec))
    lowest=vals[0]
    occupation=abs(vec@states[:,0])**2
    assert lowest < min(poles) and abs(sum(weights/(poles-lowest))-1)<1e-12
    assert abs(occupation-1/sum(weights/(poles-lowest)**2))<1e-12
    return {"allowed_bare_reps":labels,"weights":[str(x) for x in w],
            "energy_over_g":round(float(lowest),12),"bond_probability":round(float(occupation),12)}


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    spectra={}
    for gamma in cfg["higher_order_terms"]:
        rows=[line(lam,cfg["B_over_g"],gamma) for lam in cfg["dressed_sector_labels"]]
        energies=[r["energy_over_g"] for r in rows]
        spectra[str(gamma)]={"lines":rows,"gaps_over_g":
                              [round(e-energies[0],12) for e in energies[1:]],
                              "gap_ratio":round((energies[2]-energies[0])/(energies[1]-energies[0]),11)}
    low=[x["lines"][0] for x in spectra.values()]
    assert low[0]==low[1]
    assert spectra["0"]["gaps_over_g"]!=spectra["0.05"]["gaps_over_g"]
    return spectra


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    # Normalize tuple labels into JSON arrays before comparing saved results.
    data=json.dumps(result,indent=2)
    path=HERE/"results.json"
    if args.check:
        assert json.loads(path.read_bytes()) == json.loads(data)
    else:
        path.write_text(data+"\n",encoding="utf-8")
    print(hashlib.sha256(data.encode()).hexdigest()[:12])
