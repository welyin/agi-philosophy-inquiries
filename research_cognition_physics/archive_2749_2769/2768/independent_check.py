"""Check the radial contraction from full four-dimensional Christoffel symbols."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
MASS=.6
LOW,HIGH=3.,5.
AMP=.17


def profile(r):
    z=(r-LOW)/(HIGH-LOW)
    if z<=0 or z>=1:
        return 0.,0.
    p=np.exp(4.-1/(z*(1-z)))
    der=p*(1-2*z)/(z*z*(1-z)**2)/(HIGH-LOW)
    return p,der


def geometry(r,mode):
    charge=.5 if mode=="electric" else 0.
    chi=1-2*MASS/r+charge**2/r**2
    bump=profile(r)[0] if mode=="bump" else 0.
    lapse=chi*np.exp(AMP*bump)
    return lapse,chi


def metric(x,mode):
    r,theta=x[1],x[2]
    a,chi=geometry(r,mode)
    return np.diag([-a,1/chi,r*r,r*r*np.sin(theta)**2])


def christoffel(x,mode):
    step=2e-5
    dx=np.eye(4)*step
    der=np.array([(metric(x+j,mode)-metric(x-j,mode))/(2*step) for j in dx])
    inverse=np.linalg.inv(metric(x,mode))
    return .5*np.einsum("ad,dbc->abc",inverse,
                         der.transpose(1,0,2)+der.transpose(1,2,0)-der)


def ricci(x,mode):
    step=1.4e-4
    dx=np.eye(4)*step
    der=np.array([(christoffel(x+j,mode)-christoffel(x-j,mode))/(2*step) for j in dx])
    gamma=christoffel(x,mode)
    return (np.einsum("aabc->bc",der)-np.einsum("caba->bc",der)
            +np.einsum("aad,dbc->bc",gamma,gamma)-np.einsum("acd,dba->bc",gamma,gamma))


def numerical_contraction(r,mode):
    a,chi=geometry(r,mode)
    x=np.array([0.,r,.94,0.])
    ray=np.array([1/np.sqrt(a),np.sqrt(chi),0.,0.])
    return float(ray@ricci(x,mode)@ray)


def evaluate():
    worst=0.
    for mode in ["base","electric","bump"]:
        for r in [2.5,3.22,3.55,3.8,4.0,4.4,4.76,5.2]:
            _,chi=geometry(r,mode)
            expected=chi*AMP*profile(r)[1]/r if mode=="bump" else 0.
            numerical=numerical_contraction(r,mode)
            worst=max(worst,abs(expected-numerical))
    assert worst<4e-6
    # Every anchored clock outside the unsampled support is identical.
    for r in [2.,2.6,3.,5.,5.7,6.]:
        assert geometry(r,"base")==geometry(r,"bump")
    mid=4.
    a,c=geometry(mid,"bump")
    clock=np.sqrt(a/c)
    assert abs(clock-np.exp(AMP/2))<1e-13
    grid=np.linspace(LOW,mid,1201)
    # Integrand r R_nn / chi = derivative of a dimensionless logarithm.
    integrand=np.array([AMP*profile(r)[1] for r in grid])
    integral=np.sum((integrand[1:]+integrand[:-1])*np.diff(grid)/2)
    assert abs(integral-np.log(a/c))<1e-6
    q=.5
    em_mass=[r*(1-geometry(r,"electric")[1])/2 for r in (3.,4.,5.)]
    assert np.allclose(em_mass,[MASS-q*q/(2*r) for r in (3.,4.,5.)])
    return {"round":2768,"full_Ricci_local_radial_checks":24,"largest_contraction_error":round(worst,8),
            "clock_factor_at_hidden_station":round(float(clock),8),
            "one_sided_weighted_curvature_integral":round(float(integral),8),
            "hidden_contraction_samples":np.round([numerical_contraction(3.55,"bump"),numerical_contraction(4.45,"bump")],6).tolist(),
            "electrovac_enclosed_masses_at_3_4_5":np.round(em_mass,8).tolist()}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evaluate(),indent=2)+"\n").encode()
    dest=HERE/"independent_results.json"
    if args.check:
        assert dest.read_bytes()==raw
    else:
        dest.write_bytes(raw)
    print("2768 independent verified",hashlib.sha256(raw).hexdigest()[:12])
