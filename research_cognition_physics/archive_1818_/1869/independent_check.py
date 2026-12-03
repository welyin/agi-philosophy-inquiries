"""Exact grouped finite spectrum of paid thermal SWAP with a quantum action flag."""
import argparse
from decimal import Decimal as D, localcontext
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE / "independent_results.json"


def xl(x):
    return x*x.ln() if x else D(0)


def entropy_pure_flags(z, u):
    det=(1-u*u)*z*(1-z)
    lo=2*det/(1+(1-4*det).sqrt())
    return -xl(lo)-xl(1-lo)


def row(n, p, g, u):
    a=1-u*u
    base=[D(math.comb(n,k))*p**k*(1-p)**(n-k) for k in range(n+1)]
    r=[D(k)/(n*p) for k in range(n+1)]
    def depot(t):
        return sum(q*xl(1+t*(ratio-1)) for q,ratio in zip(base,r))
    df=depot(D(1))
    db=depot(g)
    info=entropy_pure_flags(g,u)
    for q,ratio in zip(base,r):
        s=1+g*(ratio-1)
        info-=q*s*entropy_pure_flags(g*ratio/s,u)
    total=db+info
    seen=a*g*df+(1-a*g)*depot(g*u*u/(1-a*g))
    assert db-D("1e-50")<=seen<=total+D("1e-50")
    assert a*g*df-D("1e-50")<=total<=g*df+D("1e-50")
    if u==1:
        assert total==db
    if u==0:
        assert abs(total-g*df)<D("1e-50")
    result={"u":float(u),"gamma":float(g),"N":n,"D_fire":float(df),"D_B":float(db),
            "D_BM":float(total),"certified_by_binary_flag":float(seen),
            "D_BM_over_gamma":float(total/g),"readout_over_gamma":float(seen/g),
            "predicted_first_order":float(a*df),"conclusive_frequency":float(a*g)}
    return result


def finite_check(p,u,g):
    # Construct four address microstates explicitly and redo the entropy from joint matrices.
    u,g,p=map(float,(u,g,p))
    v=np.array([1.,0.])
    w=np.array([u,math.sqrt(1-u*u)])
    V,W=np.outer(v,v),np.outer(w,w)
    def entropy(x):
        vals=np.linalg.eigvalsh(x)
        return -sum(t*math.log(t) for t in vals if t>1e-15)
    tau=np.diag([1-p,p])
    off=np.kron(tau,tau)
    ex=np.diag([0.,1.])
    on=(np.kron(ex,tau)+np.kron(tau,ex))/2
    flag=(1-g)*V+g*W
    state=(1-g)*np.kron(off,V)+g*np.kron(on,W)
    b=(1-g)*off+g*on
    d=sum(y*math.log(y/x) for x,y in zip(np.diag(off),np.diag(b)))
    return d+entropy(b)+entropy(flag)-entropy(state)


def run():
    previous=json.loads((HERE.parent/"1866/results.json").read_bytes(),parse_float=D)
    p=previous["p"]
    out=[]
    for n,u in ((1,D(".8")),(4,D(0)),(4,D(".8")),(4,D(1)),(64,D(".8"))):
        for den in (8,1024,1048576):
            rr=row(n,p,D(1)/den,u)
            out.append(rr)
            old=next(record for record in previous["rows"] if record["size"]==n)
            assert abs(rr["D_fire"]-float(old["clausius_deficit_nats"]))<2e-11
    g=D(1)/32
    test=row(2,p,g,D(".8"))
    assert abs(test["D_BM"]-finite_check(p,D(".8"),g))<1e-12
    return {"old_p":float(p),"local_energy_per_trigger":float(previous["gap_KG"]*(1-p)),
            "rare_thinning":out,"full_8_by_8_matrix_check":test}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true")
    check=ap.parse_args().check
    with localcontext() as ctx:
        ctx.prec=68
        result=run()
    if check:
        if result!=json.loads(OUT.read_bytes()):
            raise SystemExit("1869 independent result mismatch")
    else:
        with OUT.open("x",encoding="utf-8",newline="\n") as stream:
            stream.write(json.dumps(result,indent=2)+"\n")
    print("1869 independent PASS",hashlib.sha256(OUT.read_bytes()).hexdigest()[:12])

