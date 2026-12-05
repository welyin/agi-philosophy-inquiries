"""Coherent kickback, frequency periods, and finite fourth-root menus."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


ZERO = (Fraction(0),Fraction(0))
ONE = (Fraction(1),Fraction(0))


def add(a,b):
    return (a[0]+b[0],a[1]+b[1])


def mul(a,b):
    return (a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0])


def neg(a):
    return (-a[0],-a[1])


def evaluate(coeffs,x):
    result=ZERO
    for c in reversed(coeffs):
        result=add(mul(result,x),c)
    return result


def fourth_root_menu(q):
    m=4*q+1
    roots=[]
    for j in range(m):
        t=Fraction(j+1,50*m)
        roots.append(((1-t*t)/(1+t*t),2*t/(1+t*t)))
    poly=[ONE]
    for v in roots:
        enlarged=[ZERO]*(len(poly)+1)
        for k,coefficient in enumerate(poly):
            enlarged[k]=add(enlarged[k],mul(neg(v),coefficient))
            enlarged[k+1]=add(enlarged[k+1],coefficient)
        poly=enlarged
    a=[neg(c) for c in poly[1::2]]
    b=poly[::2]
    assert len(a)<=2*q+1 and len(b)<=2*q+1
    low=Fraction(1)
    for v in roots:
        z=mul(v,v)
        av,bv=evaluate(a,z),evaluate(b,z)
        assert av!=ZERO and bv==mul(v,av)
        # Coefficient sum of the monic product is bounded by 2**m, hence contraction.
        norm2=sum(x*x for x in (*av,*bv))
        chance=norm2/Fraction((2*q+1)*4**m)
        low=min(low,chance)
    assert low>0
    return {"queries":q,"largest_catalogue":m,"first_impossible":m+1,
            "constructed_smallest_choi_success":float(f"{float(low):.9g}"),
            "extra_original_business_Bell_probability":"1/4"}


def u(phi):
    return np.diag(np.exp(1j*np.array([phi,-phi])))


def controlled(v):
    return np.block([[v,np.zeros_like(v)],[np.zeros_like(v),np.eye(2)]])


def projector(head):
    vector=head.reshape(-1)/np.sqrt(head.shape[0])
    return np.outer(vector,vector.conj())


def trace_distance(a,b):
    return np.sum(abs(np.linalg.eigvalsh(a-b)))/2


def compute():
    maxerr=0.
    entangled=np.array([1+.2j,-.4j,.23,1.3j])/np.sqrt(1.04+.16+.23**2+1.3**2)
    for angle in np.linspace(-.31,.32,31):
        kick=controlled(u(angle)).reshape(2,2,2,2)[:,0,:,0]
        expected=np.kron(u(angle/2),np.eye(2))@entangled
        physical=np.kron(kick,np.eye(2))@entangled
        maxerr=max(maxerr,np.linalg.norm(np.outer(physical,physical.conj())-
                                        np.outer(expected,expected.conj())))
        assert np.linalg.norm(kick-np.diag([np.exp(1j*angle),1]))<1e-12
    # Borrow rationally related sources 2/3 and 5/6. Bézout gives g=1/6.
    angle=.29
    bezout=np.linalg.matrix_power(u(2*angle/3),-1)@u(5*angle/6)
    assert np.allclose(bezout,u(angle/6))
    assert maxerr<1e-12
    aliases=[]
    for depth in range(1,6):
        frac=1/(2**depth)
        a=projector(u(frac*angle))
        b=projector(u(frac*(angle+2*np.pi)))
        distance=trace_distance(a,b)
        assert abs(distance-abs(math.sin(2*math.pi*frac)))<1e-12
        aliases.append({"meetings":depth,"ordinary_choi_alias_trace_distance":round(float(distance),10)})
    assert np.isclose(aliases[1]["ordinary_choi_alias_trace_distance"],1.)
    assert np.isclose(trace_distance(projector(controlled(u(angle/2))),
                                     projector(controlled(u((angle+2*np.pi)/2)))),1.)
    return {"round":2705,"tested_first_generation_inputs":31,
            "max_entangled_business_kickback_error_12dp":round(float(maxerr),12),
            "bezout_weights":["2/3","5/6"],"generated_g":"1/6",
            "period_checks":aliases,"exact_finite_catalogues":[fourth_root_menu(q) for q in (0,1,2,3)]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    path=Path(__file__).with_name("results.json")
    result=compute()
    if check:
        assert json.loads(path.read_text(encoding="utf-8"))==result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2705 verified",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
