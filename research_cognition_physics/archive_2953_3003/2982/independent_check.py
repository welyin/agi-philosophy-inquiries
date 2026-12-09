"""Four localized charge sites; encoder/field integral, independent fiducial actuators and heat."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
L0=2*math.pi
B=1.8/math.pi
MU,SPRING=.8,2.


def geometry(K,r):
    # Jacobi equation for the mirror-symmetric polar geodesic bundle.
    # Integrating L yields the magnetic area independently, including for K < 0.
    s=0.
    area=0.
    for n in range(9):
        t=(-K)**n*r**(2*n+1)/math.factorial(2*n+1)
        s+=t
        area+=t*r/(2*n+2)
    return 2*math.pi*s,2*math.pi*area


def actual_radius(K,r,lock):
    if lock=="radius":
        return r
    lo,hi=.5*r,1.5*r
    for _ in range(58):
        mid=.5*(lo+hi)
        if geometry(K,mid)[0]/L0<r:
            lo=mid
        else:
            hi=mid
    return (hi+lo)/2


def microscopic(J,phi,T):
    h=np.zeros((4,4),complex)
    h[1,0]=h[2,1]=h[3,2]=-J
    h[0,3]=-J*np.exp(1j*phi)
    d=np.zeros_like(h)
    d[0,3]=1j*h[0,3]
    h+=h.conj().T
    d+=d.conj().T
    E,U=np.linalg.eigh(h)
    w=np.exp(-E/T); Z=sum(w); w/=Z
    entropy=-float(w@np.log(w))
    current=-float(w@np.diag(U.conj().T@d@U).real)
    return np.array([-T*math.log(Z),float(w@E),entropy,current])


def station(K,r,lock,T,b=B,integrate=False):
    physical=actual_radius(K,r,lock)
    length,area=geometry(K,physical)
    J=math.exp(-.7*(length/L0-1))
    phase=b*area
    with_field=microscopic(J,phase,T)
    delta=with_field-microscopic(J,0.,T)
    heat=T*delta[2]
    assert abs(heat-delta[1]+delta[0])<2e-13
    if integrate:
        nodes,weights=np.polynomial.legendre.leggauss(24)
        current_work=-phase/2*sum(w*microscopic(J,(x+1)*phase/2,T)[3] for x,w in zip(nodes,weights))
        assert abs(current_work-delta[0])<2e-14
    fid=geometry(K,1)[0]/L0
    moment2=(MU*b)**2/(2*SPRING)
    fixed=-moment2
    fiducial=-moment2/(1+6*(1-fid))
    cross_factor=1+400*(1-fid)*(length/L0-1)
    assert cross_factor>.95
    cross=-moment2/cross_factor
    return dict(r=physical,work=delta[0],heat_in=heat,internal_energy=delta[1],
                fixed=delta[0]+fixed,connected=delta[0]+fiducial,
                multiplied_lever=delta[0]+cross,
                lock_selects_clutch=delta[0]+(fiducial if lock=="circumference" else fixed))


def central(func,h):
    return (func(h)-func(-h))/(2*h)


def compute():
    out={}
    for T in (.4,.8):
        result={}
        for K in (-.04,.04):
            cur=station(K,1,"circumference",T,integrate=True)
            rad=station(K,1,"radius",T,integrate=True)
            other=station(K,1,"radius",T,-B)
            np.testing.assert_allclose(list(rad.values()),list(other.values()),atol=1e-13)
            for lock in ("circumference","radius"):
                heat=-T*central(lambda d:station(K,1,lock,T+d)["work"],1e-5)
                assert abs(heat-station(K,1,lock,T)["heat_in"])<3e-9
            def diff(key):
                return cur[key]-rad[key]
            result[str(K)]={"fixed_r":rad,"fixed_L":cur,"dwork":diff("work"),"dheat":diff("heat_in"),
                   "extra_cross_work_difference":diff("multiplied_lever")-diff("fixed"),
                   "extra_wrong_clutch_difference":diff("lock_selects_clutch")-diff("fixed")}
        slopes={}
        for key in ("work","heat_in","internal_energy","fixed","connected","multiplied_lever","lock_selects_clutch"):
            h=5e-5
            def deriv(lock):
                return central(lambda k:station(k,1,lock,T)[key],h)
            flat=central(lambda dr:station(0,1+dr,"radius",T)[key],1e-5)/6
            diff=deriv("circumference")-deriv("radius")
            if key=="lock_selects_clutch":
                assert abs(diff-flat-(MU*B)**2/(2*SPRING))<3e-8
            else:
                assert abs(diff-flat)<3e-8
            slopes[key]=dict(circumference=deriv("circumference"),radius=deriv("radius"),
                             difference=diff,predicted_by_flat=flat)
        result["slopes"]=slopes
        out[str(T)]=result
    return out


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x: compare(x[key],y[key])
    else:
        np.testing.assert_allclose(x,y,atol=4e-10,rtol=2e-9)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    dst=HERE/"independent_results.json"
    data=compute()
    if p.parse_args().check:
        compare(data,json.loads(dst.read_text(encoding="utf8")))
        print("2982 finite four-site ring, heat, curvature constraints and actuator alternatives OK")
    else:
        dst.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
