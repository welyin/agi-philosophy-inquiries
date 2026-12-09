"""Inverse-ray integration in the left detector's own clock and local mirror work."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
X,W=np.polynomial.legendre.leggauss(80)


def nodes(a,b):
    return (a+b)/2+(b-a)*X/2,W*(b-a)/2


def ray(x,n,b,L):
    a=n*math.pi/L
    st,ct=np.sin(a*x),np.cos(a*x)
    h=-b*st**4; h1=-4*b*a*st**3*ct; h2=-4*b*a*a*(3*st**2*ct**2-st**4)
    q=np.exp(h)
    return q,q*h1,q*(h1*h1+h2)


def p(x,n,b,L):
    pts=np.asanyarray(x)[...,None]*(1+X)/2
    return np.asanyarray(x)*np.sum(W*ray(pts,n,b,L)[0],axis=-1)/2


def pinv(v,n,b,L):
    low=np.zeros_like(v);hi=low+L
    for _ in range(51):
        m=(low+hi)/2
        too_low=p(m,n,b,L)<v
        low=np.where(too_low,m,low);hi=np.where(too_low,hi,m)
    return (low+hi)/2


def flux(a,b,c,j,C):
    return -C/(24*math.pi)*(c/a-1.5*(b/a)**2)+j*a**2


def detector(cfg,n,beta):
    L,b,C=cfg["drive_duration"],cfg["log_doppler_amplitude"],cfg["central_charge"]
    end=float(p(L,n,b,L))
    j=math.pi*C/(12*beta**2)
    u,wu=nodes(0,L)
    q,q1,q2=ray(u,n,b,L)
    R=flux(q,q1,q2,j,C)
    # Inverse side directly integrated in v. Segmenting at all extrema preserves smooth quadrature.
    left=0.
    for i in range(2*n):
        a,e=(float(p(L*s/(2*n),n,b,L)) for s in (i,i+1))
        v,wv=nodes(a,e)
        inv=pinv(v,n,b,L)
        assert np.max(abs(p(inv,n,b,L)-v))<3e-13
        g,d1,d2=ray(inv,n,b,L)
        Lflux=flux(1/g,-d1/g**3,3*d1*d1/g**5-d2/g**4,j,C)
        left+=float(wv@Lflux)
    partner=flux(1/q,-q1/q**3,3*q1**2/q**5-q2/q**4,j,C)
    V=(q-1)/(q+1)
    power=(R-j)+q*(partner-j)
    impulse=(R-j)-q*(partner-j)
    assert np.max(abs(power-V*impulse))<3e-15
    right=float(wu@R)
    lab=right+left-j*(L+end)
    assert abs(lab-float(wu@(V*impulse)))<6e-14
    distance,weights=nodes(0,b)
    length=float(weights@np.sqrt(1+np.exp(distance)))
    lower=C*(2*n*length)**2/(48*math.pi*L)
    actual=C*float(wu@((q1/q)**2*(1+1/q)))/(48*math.pi)
    # The complete outgoing right subwindow is selected in advance around the Doppler minimum.
    su,sw=nodes(.45*L/n,.55*L/n)
    fq=ray(su,n,b,L)
    local=float(sw@flux(*fq,j,C))
    assert local<0 and actual>=lower
    dS=C*math.log(math.sinh(math.pi*end/beta)/math.sinh(math.pi*L/beta))/6
    return dict(end_incoming_ray_time=end,final_mirror_position=(end-L)/2,
        baseline_subtracted_right=right-j*L,baseline_subtracted_left=left-j*end,
        incident_rays_matched_right=right-j*end,incident_rays_matched_left=left-j*L,
        total_work=lab,quantum_acceleration_term=actual,endpoint_only_lower=lower,
        chiral_entropy_change_right=dS,chiral_entropy_change_left=-dS,
        predetermined_subwindow_full_renormalized_right_energy=local)


def evaluate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    return {str(n):{str(beta):detector(cfg,n,beta) for beta in cfg["inverse_temperatures"]}
            for n in cfg["cycles"]}


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:check(a[k],b[k])
    else:assert math.isclose(a,b,abs_tol=5e-12,rel_tol=3e-10),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser();g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write",action="store_true");g.add_argument("--check",action="store_true")
    arg=ap.parse_args();data=evaluate();path=HERE/"independent_results.json"
    if arg.write:path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    else:
        check(data,json.loads(path.read_bytes()))
        print("2955 inverse outgoing clock, chiral interval, two true inputs and mirror work checked")
