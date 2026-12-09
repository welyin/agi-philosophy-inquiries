"""Scalar lapse versus independently measured cone speed in a spherical exterior."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def refractive(u,case):
    if case=="original":
        return (1-u)**-2,2*(1-u)**-3
    lapse=(1-u/2)/(1+u/2)
    if case=="inverse_lapse":
        return lapse**-2,2*lapse**-3/(1+u/2)**2
    if case=="schwarzschild":
        n=(1+u/2)**3/(1-u/2)
        return n,n*(1.5/(1+u/2)+.5/(1-u/2))
    # This case exactly matches the 2nd-order bending coefficient by moving beta.
    lapse=1-u+.625*u*u
    return lapse**-2,-2*lapse**-3*(-1+1.25*u)


def bend(e,case):
    # t=(b/r)/n rises from 0 to 1; phi=asin(t) removes the turning-point root.
    x,w=np.polynomial.legendre.leggauss(64)
    t=np.sin(np.pi*(x+1)/4)
    p=t.copy()
    for _ in range(12):
        n,dn=refractive(e*p,case)
        p-=(p-t*n)/(1-t*e*dn)
    n,dn=refractive(e*p,case)
    assert max(abs(p-t*n))<1e-13
    return np.pi/2*np.sum(w*(e*p*dn/(n-e*p*dn)))


def run(cfg):
    rows=[]
    for case,beta,coef in (("original",.5,5.),("inverse_lapse",1.,4.),
                           ("schwarzschild",1.,3.75),("bend_matched",1.125,3.75)):
        trials=[]
        for e in cfg["A_over_b"]:
            pos,neg=bend(e,case),bend(-e,case)
            even=(pos+neg)/(2*e*e*np.pi)
            odd=(pos-neg)/(2*e)
            assert abs(even-coef)<.003 and abs(odd-4)<.0003
            trials.append(dict(A_over_b=e,positive_bend=pos,odd_linear=odd,
                               even_coefficient_over_pi=even))
        rows.append(dict(case=case,beta_static=beta,second_bend_over_pi=coef,values=trials))
    identity=[]
    for N in (.9,.98,1.,1.03):
        c=N*(1+N)**2/4
        dark=N*(1-N)**2/4
        assert abs(c-dark-N*N)<1e-14
        identity.append(dict(lapse=N,target_speed=c,old_speed=N*N,
                             required_extra_speed=dark,
                             inverse_schwarzschild_index=(1-((1-N)/(1+N)))/(1+((1-N)/(1+N)))**3))
        assert abs(identity[-1]["inverse_schwarzschild_index"]-c)<1e-12
    return dict(exterior="isotropic radial coordinate, asymptotically measured b and A",
                rows=rows,speed_requirements=identity)


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)):
        return math.isclose(a,b,rel_tol=2e-8,abs_tol=1e-10)
    return a==b


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    check=ap.parse_args().check
    data=run(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    path=HERE/"results.json"
    if check:
        assert same(data,json.loads(path.read_text(encoding="utf8")))
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print([(r["case"],r["values"][-1]["even_coefficient_over_pi"]) for r in data["rows"]])
