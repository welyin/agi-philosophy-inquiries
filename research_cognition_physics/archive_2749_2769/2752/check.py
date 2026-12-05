"""Massive elastic events and rate-only transverse helicity comparisons."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K = np.array([1., 0., 0., 1.])
E = np.array([0., 1., 1j, 0.])/np.sqrt(2)
METRIC = np.array([1., -1., -1., -1.])


def dot(a, b):
    return np.sum(a*METRIC*b, axis=-1)


def elastic_pair(incoming, outgoing, m):
    assert np.isclose(incoming @ incoming, outgoing @ outgoing)
    energy = np.sqrt(m**2+incoming @ incoming)
    return np.array([np.r_[energy,t] for t in (incoming,-incoming,outgoing,-outgoing)])


def amplitude(momentum, coupling, z):
    signed = np.array([-coupling[0],-coupling[1],coupling[0],coupling[1]])
    return sum(signed*dot(momentum,E+z*K)**2/dot(momentum,K))


def measurements(momentum, couplings, h):
    signed = np.array([-couplings[0],-couplings[1],couplings[0],couplings[1]])
    V = signed @ momentum
    a, b = 2*dot(E,V), dot(K,V)
    z_grid = np.array([-2,-1,0,1,2])*h
    readings = []
    for z in z_grid:
        velocity = np.sqrt(2)*z
        observer = np.array([1.,velocity,0.,0.])/np.sqrt(1-velocity**2)
        assert abs(dot(observer,E+z*K))<1e-12 and abs(dot(K,E+z*K))<1e-12
        value = amplitude(momentum,couplings,z)
        assert abs(value-(amplitude(momentum,couplings,0)+a*z+b*z*z))<1e-12
        readings.append(abs(value)**2)
    return np.array(readings), b


def even_difference(values, h):
    d1 = (values[1]+values[3])/2-values[2]
    d2 = (values[0]+values[4])/2-values[2]
    return (d2-4*d1)/(12*h**4)


def run():
    d = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    m, h, pz = d["mass"], d["h"], d["pz"]
    px = m*h/np.sqrt(1-h*h)
    fake = elastic_pair(np.array([px,0.,-pz]),np.array([px,0.,pz]),m)
    transverse = elastic_pair(np.array([.3,.4,0.]),np.array([-.4,.3,0.]),m)
    wrong, b0 = measurements(fake,d["charges"],h)
    held, b1 = measurements(transverse,d["charges"],h)
    good, _ = measurements(transverse,[1,1],h)
    assert np.allclose(good,good[0]) and np.allclose(wrong[1:4],wrong[2])
    assert np.allclose(wrong[[0,4]]/wrong[2],49.)
    assert np.isclose(b1,0) and max(held)-min(held)>.0001
    w0, w1 = d["mixture_weights"]
    averaged = w0*wrong+w1*held
    b2 = even_difference(averaged,h)
    assert np.isclose(b2,w0*b0**2+w1*b1**2)
    tiny = d["absolute_even_contrast_error"]
    return {"round":2752, "observer_velocities":np.round(np.arange(-2,3)*h*np.sqrt(2),8).tolist(),
            "unequal_charge_three_view_alias":np.round(wrong,10).tolist(),
            "two_held_out_rates_over_center":np.round(wrong[[0,4]]/wrong[2],8).tolist(),
            "equal_charge_transverse_rates":np.round(good,10).tolist(),
            "rate_only_mixture_b_squared":round(float(b2),9),
            "rms_b_upper_for_even_error_budget":round(float(np.sqrt(5*tiny/(12*h**4))),9)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        assert path.read_bytes()==payload
    else:
        path.write_bytes(payload)
    print("2752 main",hashlib.sha256(payload).hexdigest()[:12])
