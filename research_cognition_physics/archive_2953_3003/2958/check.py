"""Finite interval modular weighting from timing variations and a held-out asymmetric reading."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial

HERE=Path(__file__).resolve().parent


def subdivide(coeff):
    rows=[coeff]
    while len(rows[-1])>1:
        last=rows[-1]
        rows.append([(a+b)/2 for a,b in zip(last,last[1:])])
    return [r[0] for r in rows], [r[-1] for r in reversed(rows)]


def derivative_bounds():
    # Exact Bernstein coefficients of (4*x*(1-x))^4 and its first three derivatives.
    coeff=[Fraction(0)]*9
    coeff[4]=Fraction(256,70)
    bounds=[]
    for order in range(4):
        cells=[coeff]
        for refinement in range(5):
            cells=[z for b in cells for z in subdivide(b)]
        bounds.append(float(max(abs(t) for row in cells for t in row))+1e-12)
        coeff=[(len(coeff)-1)*(b-a) for a,b in zip(coeff,coeff[1:])]
    return bounds


def pulse(c,eps,x):
    length,beta,C=c["L"],c["beta"],c["C"]
    P=Polynomial([0,4,-4])**4
    q=1+eps*P.deriv()(x)
    qp=eps*P.deriv(2)(x)/length
    qpp=eps*P.deriv(3)(x)/length**2
    j=math.pi*C/(12*beta**2)
    stress=j*(q*q-1)-C/(24*math.pi)*(qpp/q-1.5*(qp/q)**2)
    a=math.pi*length/beta
    w=2*beta*np.sinh(a*x)*np.sinh(a*(1-x))/math.sinh(a)
    w_alt=w*(1+c["competitor_amplitude"]*4*x*(1-x)*(2*x-1))
    return w,w_alt,stress


def calculate(c):
    L,beta,C=c["L"],c["beta"],c["C"]
    b=derivative_bounds()
    quad,weights=np.polynomial.legendre.leggauss(96)
    x=(quad+1)/2
    out=[]
    for eps in c["epsilons"]:
        d=abs(eps)*b[1]
        qmin=1-d
        assert qmin>0
        bound=math.pi*C/(12*beta**2)*(2*d+d*d)+C/(24*math.pi)*(
            abs(eps)*b[3]/(L**2*qmin)+1.5*(eps*b[2]/(L*qmin))**2)
        # Window centers approximate smooth weights. A smoothed pulse can extend one bin from its center.
        w_slope=4*math.pi+4*beta/L
        halfwidth=(w_slope*L/c["bins"])*(L*bound) + 2*beta*c["aggregate_absolute_window_energy_error"]
        halfwidth+=c["joint_endpoint_entropy_and_weight_calibration_error"]
        w,alt,stress=pulse(c,eps,x)
        K=L/2*float(weights@(w*stress))
        K_alt=L/2*float(weights@(alt*stress))
        xs=(np.arange(c["bins"])+0.5)/c["bins"]
        a,h,flux=pulse(c,eps,xs)
        bins_true=float(L*np.mean(a*flux))
        bins_alt=float(L*np.mean(h*flux))
        assert max(abs(K-bins_true), abs(K_alt-bins_alt))<1e-7
        assert K>0
        if eps>0: assert K_alt+2*halfwidth<0
        out.append({"epsilon":eps,"certified_q_min":qmin,"stress_bound":bound,"K_minus_S":K,
                    "competing_K_minus_S":K_alt,"right_chiral_interval_entropy_change":0.,
                    "aggregate_error_bound":halfwidth,"midpoint_K":bins_true,"midpoint_alt":bins_alt})
    assert abs(out[0]["K_minus_S"]-out[1]["K_minus_S"])<1e-12
    return {"derivative_supremum_bounds":b,"asymmetric_pulse":out}


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):check(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=3e-13)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    op=ap.add_mutually_exclusive_group(required=True)
    op.add_argument("--write",action="store_true");op.add_argument("--check",action="store_true")
    args=ap.parse_args()
    r=calculate(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if args.write: path.write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")
    else:
        check(r,json.loads(path.read_bytes()))
        print("2958 positive causal interval relative entropy and excluded odd energy weight checked.")
