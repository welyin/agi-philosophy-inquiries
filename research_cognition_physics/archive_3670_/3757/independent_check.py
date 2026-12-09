"""Causal response of a calibrated yz face to one real circulation."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def face_modes(dev,z):
    L=dev["cells_per_axis"]
    freq, weights = [], []
    for m in itertools.product(range(L),repeat=3):
        if not any(m):
            continue
        d=2*np.sin(np.pi*np.array(m)/L)
        curl=np.cross(d,np.eye(3)).T
        kmat=curl.T@np.diag(1+dev["lambda"]*d*d)@curl
        val,pol=np.linalg.eigh(kmat)
        for i in (1,2):
            v=math.sqrt(val[i])
            freq.append(dev["f0_Hz"]*v)
            weights.append(z*(curl@pol)[0,i]**2/(2*L**3*v))
    return np.array(freq), np.array(weights)


def difference(a,axis,adjoint=False):
    return np.roll(a,1 if adjoint else -1,axis=axis)-a


def curl(a,adjoint=False):
    sign=-1 if adjoint else 1
    return np.stack([sign*(difference(a[(i+2)%3],(i+1)%3,adjoint)
                    -difference(a[(i+1)%3],(i+2)%3,adjoint)) for i in range(3)])


def real_time(dev,z,t):
    L=dev["cells_per_axis"]
    unit=np.zeros((3,L,L,L))
    unit[0,0,0,0]=1
    path=curl(unit,adjoint=True)
    assert np.sum(path*path)==4
    def stiffness(a):
        b=curl(a)
        for i in range(3):
            b[i] += dev["lambda"]*difference(difference(b[i],i),i,adjoint=True)
        return curl(b,adjoint=True)
    s=2*np.pi*dev["f0_Hz"]*t
    term=z*s*path
    result=term.copy()
    for i in range(1,22):
        term=-s*s*stiffness(term)/((2*i)*(2*i+1))
        result+=term
    return float(np.sum(path*result))


def calculate():
    cfg=read(HERE/"pulse_inputs.json")
    dev=read(HERE/cfg["device"])
    old=read(HERE/cfg["electrometer"])
    row=old["rows"][cfg["z_index"]]
    z=row["z"]
    f,lam=face_modes(dev,z)
    assert len(f)==430
    mean_work_hz=float(f@lam)
    f0=dev["f0_Hz"]
    np.testing.assert_allclose(mean_work_hz,2*z*f0,rtol=2e-12)
    angular=2*np.pi*f
    slope_limit=2*np.sum(angular*lam)
    var=[]
    for t in cfg["thermal_examples_kelvin"]:
        var.append(float(lam@(1/np.tanh(dev["Planck_Js"]*f/(2*dev["Boltzmann_J_per_K"]*t)))))
    np.testing.assert_allclose(var,row["face_variance_at_0_cold_hot_rad2"][1:],rtol=2e-12)
    result=[]
    for width in cfg["pulse_width_ps"]:
        width_s=width*1e-12
        filt=np.sinc(f*width_s)
        b=2*float(lam@np.abs(filt))
        by_time=[]
        for delay in cfg["probe_delays_ps"]:
            if delay < width/2:
                continue
            t=delay*1e-12
            phi=2*float((lam*filt)@np.sin(angular*t))
            if not width and delay<=30:
                np.testing.assert_allclose(phi,real_time(dev,z,t),atol=2e-12)
            by_time.append({"delay_ps":delay,"signed_shift_for_positive_kick_rad":phi,
                "reversal_difference_rad":2*phi,
                "reversal_asymmetry_with_ideal_reference_cold_hot":[math.exp(-v/2)*math.sin(phi) for v in var]})
        result.append({"width_ps":width,"max_possible_phase_all_later_delays_rad":b,
                     "mean_delivery_work_over_h_Hz":float((f*lam)@(filt**2)),"after_delivery":by_time})
    jitter=cfg["timing_halfwidth_ps"]*1e-12
    return {"z":z,"work_over_h_Hz_instantaneous":mean_work_hz,"thermal_variances_rad2":var,
            "thermal_visible_cold_hot":[math.exp(-v/2) for v in var],
            "phase_error_rad_per_signed_trial_from_registered_jitter":float(slope_limit*jitter),
            "rows":result}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for v,w in zip(a,b):
            compare(v,w)
    else:
        np.testing.assert_allclose(a,b,rtol=2e-9,atol=1e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=calculate()
    if args.check:
        compare(out,read(HERE/"independent_results.json"))
        print("3757 real-space pulse, Fourier response, work and late-window bounds checked")
    else:
        print(json.dumps(out,indent=2,allow_nan=False))
