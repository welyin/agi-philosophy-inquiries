"""Smooth double-pulse FRW histories with equal light phases and comoving-clock time."""
import argparse
import json
from math import cos,exp,hypot,pi,sin,sqrt
from pathlib import Path

import numpy as np


ROOT=Path(__file__).resolve().parent
AMPLITUDE=.9
HOLD=pi/(2*1.25)


def segment(omega,w0,time):
    c,s=cos(omega*time),sin(omega*time)
    return np.array([[c,w0/omega*s],[-omega/w0*s,c]])


def amplitudes(m):
    a,b=m[0]
    c,d=m[1]
    return (a+d+1j*(c-b))/2,(a-d-1j*(b+c))/2


def simulate(mass,k,steps):
    w0=hypot(mass,k)
    dt=1/steps
    times=(np.arange(steps)+.5)*dt
    shape=AMPLITUDE*np.sin(pi*times)**4
    single=np.eye(2)
    for h in shape:
        single=segment(sqrt(w0*w0+mass*mass*h),w0,dt)@single
    alpha,beta=amplitudes(single)
    np.testing.assert_allclose(abs(alpha)**2-abs(beta)**2,1.,atol=5e-12)
    estimate={}
    for label,delay in (("adjacent",0.),("separated",HOLD)):
        free=segment(w0,w0,delay)
        pad=segment(w0,w0,HOLD-delay)
        total=pad@single@free@single
        final_a,final_b=amplitudes(total)
        n=abs(final_b)**2
        analytic_n=4*abs(beta)**2*(alpha*np.exp(-1j*w0*delay)).real**2
        np.testing.assert_allclose(n,analytic_n,atol=2e-13)
        if mass==0:
            assert n<1e-24
            n=0.
        # Independent work ledger through every small change in squared frequency.
        m=np.eye(2)
        work=0.
        for rest in (delay,HOLD-delay):
            last=0.
            for h in shape:
                variance=float(np.dot(m[0],m[0]))/(2*w0)
                work+=.5*mass**2*(h-last)*variance
                m=segment(sqrt(w0*w0+mass*mass*h),w0,dt)@m
                last=h
            work-=.5*mass**2*last*float(np.dot(m[0],m[0]))/(2*w0)
            m=segment(w0,w0,rest)@m
        np.testing.assert_allclose(total,m,atol=6e-12)
        np.testing.assert_allclose(2*work,2*w0*n,atol=3e-12)
        # Duhamel with the skew free rotor removed; Fourier-coefficient error <= matrix norm.
        v=mass*mass*AMPLITUDE/w0
        norm_bound=exp(2*v)*2*pi*v*dt
        low=max(0.,sqrt(n)-norm_bound)**2
        high=(sqrt(n)+norm_bound)**2
        estimate[label]={"pair_mean":n,"joint_nonempty_probability":n/(1+n),
                         "per_pair_of_modes_work":2*work,"abs_beta_bound":norm_bound,
                         "rigorous_joint_probability_interval":[low/(1+low),high/(1+high)]}
    optical_phase=k*(2+HOLD)
    return {"comoving_proper_time":float(2*np.mean(np.sqrt(1+shape))+HOLD),
            "common_photon_phase_radians":optical_phase,
            "one_pulse_alpha_re_im":[alpha.real,alpha.imag],"one_pulse_abs_beta":abs(beta) if mass else 0.,
            "work_points":estimate}


def calculate():
    result={}
    for mass,k in ((1.,.75),(1.,1.5),(0.,.75)):
        val=simulate(mass,k,16384)
        rough=simulate(mass,k,2048)
        assert abs(val["comoving_proper_time"]-rough["comoving_proper_time"])<1e-11
        for setting in val["work_points"]:
            n=val["work_points"][setting]["joint_nonempty_probability"]
            lower,upper=rough["work_points"][setting]["rigorous_joint_probability_interval"]
            assert lower-2e-12<=n<=upper+2e-12
        result[f"mass_{mass:g}_k_{k:g}"]=val
    return result


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,atol=1e-11,rtol=1e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    target=ROOT/"independent_results.json"
    if args.write:
        with target.open("w",encoding="utf-8") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        compare(result,json.loads(target.read_bytes()))
        print("3017 independent: equal light and proper-clock phase, massive field pair counts and supplied work verified")
