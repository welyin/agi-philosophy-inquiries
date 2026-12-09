"""Independent minor test, using measured edges (MIT) or parent absolute lines (PTB)."""
import argparse
import itertools
import json
import math
from decimal import Decimal as D, getcontext
from pathlib import Path

import numpy as np


getcontext().prec=50
HERE=Path(__file__).resolve().parent
def dec(s):
    return [D(x) for x in s.split()]


MIT=dict(
    edges=True,
    alpha=dec("2179098930 2044854780 1583068420 1509055290"),
    sa=dec("210 340 360 280"),
    gamma=dec("-4438160300 -4149190380 -3132321600 -2976391600"),
    sg=dec("500 450 500 480"),
    mass=dec("70.1136195 68.50689049 66.95865195 65.47407821"),
    sm=dec(".0000036 .00000063 .00000064 .00000065"))
# Door Supplemental table VIII. The subtracted THz constants cancel in edge differences.
PTB=dict(
    edges=False,
    alpha=dec("481090977315.9 478911878447.9 476867027166.9 475283963017.6 473774909821.9"),
    sa=dec("3.4 4.1 2.7 4.0 2.4"),
    gamma=dec("108197800720.0 112635960391.1 116785150892.3 119917471350.4 122893863395.6"),
    sg=dec("11.1 11.1 11.1 11.1 11.1"),
    mass=dec(".976715921749 .988355799258 1 1.011649212140 1.023305557965"),
    sm=dec("4e-12 4e-12 0 4e-12 4e-12"))
PUBLISHED_A=dec("2179098868.0 2044851281.0 1583064149.3 1509053195.8")
PUBLISHED_G=dec("-4438159671.1 -4149190501.1 -3132320458.1 -2976392045.3")


def diff(x):
    return [a-b for a,b in zip(x,x[1:])]


def edges(cfg, values, is_mass=False):
    if cfg["edges"]:
        return values
    return diff([1/z for z in values] if is_mass else values)


def minors(x,m,j):
    # Vector perpendicular to the two three-vectors, scaled to unit held-out coefficient.
    minor=x[0]*m[2]-x[2]*m[0]
    weights=[D(0)]*4
    weights[j]=D(1)
    weights[0]=-(x[j]*m[2]-x[2]*m[j])/minor
    weights[2]=-(x[0]*m[j]-x[j]*m[0])/minor
    return weights, minor


def raw_weights(cfg, w):
    if cfg["edges"]:
        return w
    return [w[0],w[1]-w[0],w[2]-w[1],w[3]-w[2],-w[3]]


def corners(center, sigma, k, active):
    opts=[(v-k*s,v+k*s) if i in active and s else (v,)
          for i,(v,s) in enumerate(zip(center,sigma))]
    yield from itertools.product(*opts)


def audit(cfg,j):
    x=edges(cfg,cfg["alpha"])
    m=edges(cfg,cfg["mass"],True)
    y=edges(cfg,cfg["gamma"])
    w,minor=minors(x,m,j)
    f=(y[0]*m[2]-y[2]*m[0])/minor
    h=(x[0]*y[2]-x[2]*y[0])/minor
    nominal=sum(a*b for a,b in zip(w,y))
    optical_parent=raw_weights(cfg,w)
    jac_mass=(w if cfg["edges"] else [-p/n**2 for p,n in zip(optical_parent,cfg["mass"])])
    gradient=[float(v*s) for v,s in zip(optical_parent,cfg["sg"])]
    gradient.extend(float(-f*v*s) for v,s in zip(optical_parent,cfg["sa"]))
    gradient.extend(float(-h*v*s) for v,s in zip(jac_mass,cfg["sm"]))
    active={0,j,2} if cfg["edges"] else {0,1,2,3,j,j+1}
    certified={}
    for k in (1,3,5):
        low,high=D("Infinity"),D("-Infinity")
        for alpha in corners(cfg["alpha"],cfg["sa"],k,active):
            xx=edges(cfg,alpha)
            for mass in corners(cfg["mass"],cfg["sm"],k,active):
                weight,den=minors(xx,edges(cfg,mass,True),j)
                # Denominator is multi-affine in the primitive optical lines and reciprocal mass ratios.
                assert den*minor>0
                z=sum(b*v for b,v in zip(weight,y))
                gspan=k*sum(abs(v)*s for v,s in zip(raw_weights(cfg,weight),cfg["sg"]))
                low,high=min(low,z-gspan),max(high,z+gspan)
        certified[str(k)]=[float(low),float(high)]
    return (dict(pair=f"{168+2*j}:{170+2*j}",measured_Hz=float(y[j]),
                 predicted_Hz=float(y[j]-nominal),measured_minus_predicted_Hz=float(nominal),
                 stable_denominator=float(minor),common_spectral_factor=float(f),
                 mass_coefficient_in_this_scale=float(h),corner_bounds_Hz=certified),
            np.array(gradient))


def aggregate(cfg):
    rr,jac=zip(*(audit(cfg,j) for j in (1,3)))
    jmat=np.array(jac)
    # Illustrative independent-parent budget; for old mass vector use printed Hur S3.
    rho=np.eye(jmat.shape[1])
    if cfg["edges"]:
        mass_rho=np.array([[1,-.4430,.1879,-.0906],[-.4430,1,-.4241,.2045],
                           [.1879,-.4241,1,-.4822],[-.0906,.2045,-.4822,1]])
        rho[-4:,-4:]=mass_rho
    cov=jmat@rho@jmat.T
    return dict(rows=rr, conditional_linearized_cov_Hz2=cov.tolist(),
                conditional_residual_correlation=cov[0,1]/math.sqrt(cov[0,0]*cov[1,1]))


def calculate():
    new_a,new_y=edges(PTB,PTB["alpha"]),edges(PTB,PTB["gamma"])
    diff_round=[max(abs(x-v) for x,v in zip(d,p)) for d,p in ((new_a,PUBLISHED_A),(new_y,PUBLISHED_G))]
    assert max(diff_round)<=D(".1")
    a, b = aggregate(MIT), aggregate(PTB)
    assert a["rows"][1]["corner_bounds_Hz"]["5"][0]>0
    assert b["rows"][0]["corner_bounds_Hz"]["5"][1]<0 and b["rows"][1]["corner_bounds_Hz"]["5"][0]>0
    return dict(Hur2022_raw_adjacent=a,Door2025_absolute_parents=b,
                newer_max_TableVIII_to_TableI_rounding_Hz=[float(v) for v in diff_round],
                published_PTB_minus_MIT_alpha_Hz=[float(b-a) for a,b in zip(MIT["alpha"],PUBLISHED_A)],
                published_PTB_minus_MIT_gamma_Hz=[float(b-a) for a,b in zip(MIT["gamma"],PUBLISHED_G)])


def almost(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(almost(x[k],y[k]) for k in x)
    if isinstance(x,(list,tuple)):
        return len(x)==len(y) and all(almost(a,b) for a,b in zip(x,y))
    if isinstance(x,str):
        return x==y
    return math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-8)


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("--check",action="store_true")
    cfg=cmd.parse_args()
    data=calculate()
    out=HERE/"independent_results.json"
    if cfg.check:
        assert almost(data,json.loads(out.read_text(encoding="utf8")))
        print("PASS: 2022 raw shifts, 2025 absolute parents, determinant and finite covariance-free boxes")
    else:
        out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
