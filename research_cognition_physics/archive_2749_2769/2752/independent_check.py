"""Verify the normalized observed helicity coefficients directly on elastic on-shell events."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SIGNS = np.array([-1, -1, 1, 1])
METRIC = np.array([1.,-1.,-1.,-1.])
K = np.array([1.,0.,0.,1.])
E = np.array([0.,1.,1j,0.])/np.sqrt(2)


def product(p, q):
    return (p*METRIC) @ q


def covariant_polarization(z):
    speed = np.sqrt(2)*z
    observer = np.array([1,speed,0,0])/np.sqrt(1-speed**2)
    transverse = E - K*product(observer,E)/product(observer,K)
    assert abs(product(observer,transverse))<1e-12 and abs(product(K,transverse))<1e-12
    assert abs(product(transverse,transverse.conj())+1)<1e-12
    return transverse


def scatter(p,q,masses):
    assert abs(p@p-q@q)<1e-10
    def particle(momentum,mass):
        return np.r_[np.sqrt(mass*mass+momentum@momentum),momentum]
    legs=np.stack([particle(p,masses[0]),particle(-p,masses[1]),particle(q,masses[0]),particle(-q,masses[1])])
    assert np.max(np.abs(SIGNS@legs))<1e-12
    return legs


def amplitude(legs, g, z):
    pol=covariant_polarization(z)
    return np.sum(SIGNS*np.tile(g,2)*product(legs,pol)**2/product(legs,K))


def direct_case(legs, gs, h):
    zs=[0.,h,-h,2*h,-2*h]
    c,plus,minus,plus2,minus2=[amplitude(legs,gs,z) for z in zs]
    intens=np.abs([c,plus,minus,plus2,minus2])**2
    d1=(intens[1]+intens[2])/2-intens[0]
    d2=(intens[3]+intens[4])/2-intens[0]
    weighted=(SIGNS*np.tile(gs,2))@legs
    a,b=2*product(weighted,E),product(weighted,K)
    assert abs(plus-c-a*h-b*h*h)<4e-12
    assert abs(minus-c+a*h-b*h*h)<4e-12
    assert abs(d2-4*d1-12*h**4*abs(b)**2)<3e-11
    delta=max(abs(d1),abs(d2))
    bound_b=np.sqrt(5*delta/(12*h**4))
    assert abs(b)<=bound_b+1e-6
    assert abs(a)**2<=delta/h**2+2*abs(c)*bound_b+1e-9
    return intens


def evaluate():
    rng=np.random.default_rng(2752)
    h=.2
    for it in range(256):
        p=rng.normal(size=3)
        q=rng.normal(size=3)
        q*=np.linalg.norm(p)/np.linalg.norm(q)
        legs=scatter(p,q,rng.uniform(.3,2.3,2))
        gs=rng.normal(size=2)
        observed=direct_case(legs,gs,h)
        r=legs[2]-legs[0]
        assert product(r,r)<0
        assert np.ptp(observed)>1e-13
        equal=direct_case(legs,np.repeat(gs[0],2),h)
        assert np.ptp(equal)<2e-12
    px=h/np.sqrt(1-h*h)
    legs=scatter(np.array([px,0.,-.42]),np.array([px,0.,.42]),[1.,1.])
    actual=direct_case(legs,[1.,2.],h)
    ratio=actual/actual[0]
    assert np.allclose(ratio,[1,1,1,49,49])
    p,q=np.array([.4,0,.3]),np.array([0,.4,.3])
    legs=scatter(p,q,[1.,2.])
    transverse=direct_case(legs,[1.,2.],h)
    assert abs(product(legs[2]-legs[0],K))<1e-12
    assert (transverse[1]+transverse[2])/2-transverse[0]>0
    return {"round":2752,"unequal_and_equal_coupling_elastic_events_each":256,
            "normalized_three_frame_alias_and_five_frame_holdout":np.round(ratio,8).tolist(),
            "true_transverse_recoil_three_frame_excess":round(float((transverse[1]+transverse[2])/2-transverse[0]),9),
            "actual_observer_screen_projection_verified":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evaluate(),indent=2)+"\n").encode()
    out=HERE/"independent_results.json"
    if args.check:
        assert out.read_bytes()==raw
    else:
        out.write_bytes(raw)
    print("2752 independent verified",hashlib.sha256(raw).hexdigest()[:12])
