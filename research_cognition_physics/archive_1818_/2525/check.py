"""Exact finite-inventory probability that only the predeclared address is active."""
import argparse
import hashlib
import itertools
import json
from fractions import Fraction
from math import factorial, prod
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent

def falling(n,k):
    return factorial(n)//factorial(n-k)

def one_active(counts, f):
    n=sum(counts[0])
    assert all(sum(c)==n for c in counts)
    ni=[c[1] for c in counts]
    nf=[c[y] for c,y in zip(counts,f)]
    imax,fmax=min(ni),min(nf)
    H=min(n,imax+fmax)
    D=falling(n,H)**3
    U=[prod(falling(v,t) for v in ni)//factorial(t) for t in range(imax+1)]
    V=[prod(falling(v,r) for v in nf)//factorial(r) for r in range(fmax+1)]
    denominators=[falling(n-k,H-k)**3 for k in range(H+1)]
    moments=[0]*(H+1)
    exact_i=exact_f=0
    for t,ut in enumerate(U):
        for r,vr in enumerate(V[:H-t+1]):
            k=r+t
            term=ut*vr*denominators[k]
            moments[k]+=term
            if k:
                sign=1 if k%2 else -1
                exact_i+=sign*t*term
                exact_f+=sign*r*term
    # G(u,v)=sum E[C(I,t) C(F,r)] (u-1)^t (v-1)^r.
    p1=Fraction(exact_i+exact_f,D)
    assert p1==sum((-1)**(j-1)*j*Fraction(moments[j],D) for j in range(1,H+1))
    assert 0<=p1<=1 and exact_i>=0 and exact_f>=0
    return n,Fraction(exact_i,D),Fraction(exact_f,D),Fraction(moments[1],D)


def small_test(f):
    rows=[[1,1,1]]*4
    n,ci,cf,_=one_active(rows,f)
    permutations=list(itertools.permutations(range(3)))
    got_i=got_f=0
    for order in itertools.product(permutations,repeat=4):
        words=list(zip(*order))
        a,b=words.count((1,)*4),words.count(tuple(f))
        if a+b==1:
            got_i+=a
            got_f+=b
    assert Fraction(got_i,len(permutations)**4)==ci
    assert Fraction(got_f,len(permutations)**4)==cf
    assert n==3


def summary(counts,f):
    n,pi,pf,mean=one_active(counts,f)
    p=pi+pf
    exact=str(p/n)
    return {"mean_active":float(mean),"exactly_one_i_anywhere":float(pi),
            "exactly_one_f_anywhere":float(pf),"exactly_one_anywhere":float(p),
            "predeclared_success":float(p/n),
            "exact_predeclared_reduced_fraction_sha256":hashlib.sha256(exact.encode()).hexdigest(),
            "expected_batches_per_accepted_predeclared":float(n/p),
            "expected_raw_blocks_per_accepted_predeclared":float(n*n/p)}


def neutral_filter_test(eta):
    # Build the corrected single outputs, then actually project two received
    # samples onto the ordered opposite-copy words (i f, f i).
    ghz=np.array([1.,1.])/np.sqrt(2.)
    target=np.array([1.,-1j])/np.sqrt(2.)
    worst=1.
    for v,r in [(1.,0.),(eta,0.),(eta,.99*np.sqrt(1-eta**2))]:
        for s1,s2 in itertools.product((-1,1),repeat=2):
            samples=[np.array([[1+s*r,1j*v],[-1j*v,1-s*r]])/2 for s in (s1,s2)]
            assert np.isclose((target.conj()@samples[0]@target).real,(1+v)/2)
            product_state=np.kron(*samples)
            projected=product_state[np.ix_([1,2],[1,2])]
            q=np.trace(projected).real
            fidelity=(ghz@projected@ghz).real/q
            assert np.isclose(q,(1-s1*s2*r*r)/2)
            assert np.isclose(fidelity,.5+v*v/(2*(1-s1*s2*r*r)))
            assert q>=eta**2/2-1e-12 and fidelity>=1/(2-eta**2)-1e-12
            worst=min(worst,fidelity)
    return round(float(worst),12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    inventory=json.loads((HERE/cfg["previous_inventory"]).read_bytes())
    train=json.loads((HERE/cfg["previous_train"]).read_bytes())
    source=json.loads((HERE/cfg["previous_source"]).read_bytes())
    f=source["flipped"]
    assert source["initial"]==[1]*4 and f==[0,2,2,0]
    assert inventory["counts_012"]==[cfg[name+"_counts"] for name in cfg["rail_assignment_original"]]
    assert train["multiple_reflection_bound"]["R_entire_fixed_stock_lower"]>7
    small_test(f)
    cases={}
    for label in ("original","rewired"):
        rows=[cfg[name+"_counts"] for name in cfg["rail_assignment_"+label]]
        assert all(sum(r)==cfg["expected_size"] for r in rows)
        cases[label]=summary(rows,f)
    eta=float(cfg["single_flight_eta"])
    data={"round":2525,"exact_integer_arithmetic_for_inventories":True,"cases":cases,
          "least_neutral_fidelity_in_three_checked_overlaps":neutral_filter_test(eta),
          "flight_single_GHZ_fidelity_min":(1+eta)/2,
          "two_copy_neutral_filter_acceptance_min":eta**2/2,
          "two_copy_conditional_neutral_GHZ_fidelity_min":1/(2-eta**2)}
    payload=(json.dumps(data,indent=2,sort_keys=True)+"\n").encode()
    dest=HERE/"results.json"
    if check:
        assert json.loads(dest.read_bytes())==data
    else:
        dest.write_bytes(payload)
    print("2525 main",hashlib.sha256(payload).hexdigest()[:12])
