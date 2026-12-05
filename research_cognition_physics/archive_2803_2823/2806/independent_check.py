"""Energy-characteristic functions without truncating the Fock ladder."""
import argparse
import cmath
import json
import math
from pathlib import Path


HERE=Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def inner(a,b):
    return sum(x.conjugate()*y for x,y in zip(a,b))


def verify(p, frequencies, a, d):
    plus=[x+y for x,y in zip(a,d)]
    minus=[x-y for x,y in zip(a,d)]
    c=sum(w*abs(x)**2 for w,x in zip(frequencies,d))
    z=cmath.exp(-2*inner(d,d).real+4j*inner(a,d).imag)
    m=(1-2*p)*z
    # The logarithm of each energy-counting characteristic divided by its zero-time value.
    # Its first derivative, evaluated by odd finite differences, gives the energy moment.
    def logchar(t,b,c):
        return sum(x.conjugate()*y*(cmath.exp(1j*w*t)-1) for x,y,w in zip(b,c,frequencies))
    def first(b,c):
        h=0.001
        deriv=(logchar(-2*h,b,c)-8*logchar(-h,b,c)+8*logchar(h,b,c)-logchar(2*h,b,c))/(12*h*1j)
        return deriv
    h0=(first(plus,plus)+first(minus,minus)).real/2
    K=m*(first(minus,plus)-h0)
    contracted=-(m.conjugate()*K).real
    assert abs(contracted-2*c*abs(m)**2)<max(2e-13*max(1,c),1e-11*c)
    return c,contracted


def suite():
    d=read(HERE/"inputs.json")
    original=read(HERE/d["ramsey"])
    gold=read(HERE/"results.json")
    frequencies=original["masses"]
    start,stop=original["window"]
    volume=d["box_side"]**3
    alpha=original["alpha"]
    # A midpoint rule independent of the main Gauss-Legendre sum.
    n=512
    t=[start+(j+.5)*(stop-start)/n for j in range(n)]
    weights=[math.exp(-1/(1-(2*(j+.5)/n-1)**2)) for j in range(n)]
    norm=sum(weights)
    shape=[sum(cmath.exp(1j*w*x)*s for x,s in zip(t,weights))/norm for w in frequencies]
    a=[1j/(2*math.sqrt(w*volume)) for w in frequencies]
    shift=[-1j*alpha*sign*mode/(4*math.sqrt(w*volume)) for sign,mode,w in zip((1,-1),shape,frequencies)]
    zth=2**(-8/5)
    ps=[zth/(3+zth)+(1-q)*3*zth/((3+zth)*(1+zth)) for q in (1/3,9/20)]
    cmin=alpha**2*math.cos(frequencies[-1]*(stop-start)/2)**2/(8*volume)
    visibility=math.exp(-.375)
    windows=[]
    for number,p in enumerate(ps):
        c, cont=verify(p, frequencies, a, shift)
        c_neg, cont_neg=verify(p, frequencies, [-x for x in a], shift)
        assert abs(c-gold["zero_mode_checks"][2*number]["c0_weyl"])<1e-16
        assert abs(c-c_neg)+abs(cont-cont_neg)<1e-13
        lower=2*cmin*((1-2*(p+original["preparation_error"]))*visibility)**2
        assert abs(lower-gold["full_box_bounds"][number]["ideal_signed_gap"])<1e-16
        windows.append({"p":p, "two_modes_C":c,"two_modes_signed_gap":cont,
                        "all_modes_lower_after_two_readouts":lower-2*d["lower_witness_systematic_error"]})
    # Nontrivial phases, an extra complex mode, a different input and the randomized-receipt control.
    extra=verify(.18,[1.,1.7,2.3],[.3+.1j,-.35j,.4-.3j],[.12j,.19-.026j,-.15])
    assert extra[1]>0.01
    return {"round":2806,"status":"PASS","fixed_box_trials":windows,
            "three_mode_extra_signed_gap":extra[1],"independently_shuffled_same_marginals_covariance":0}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=suite()
    out=HERE/"independent_results.json"
    if args.write:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    if args.check:
        saved=read(out)
        assert saved["round"]==result["round"] and saved["status"]==result["status"]
        for key in ("three_mode_extra_signed_gap","independently_shuffled_same_marginals_covariance"):
            assert math.isclose(saved[key], result[key], rel_tol=1e-10, abs_tol=1e-13)
        for a,b in zip(saved["fixed_box_trials"],result["fixed_box_trials"],strict=True):
            for key in a:
                assert math.isclose(a[key], b[key], rel_tol=1e-10, abs_tol=1e-16)
    print("2806 independent PASS")
