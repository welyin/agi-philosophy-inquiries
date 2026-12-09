"""A finite-mass null-impulse experiment and a two-clock common-support test."""
import argparse
import json
from math import erf, hypot, pi, sqrt
from pathlib import Path

import numpy as np


T=2*pi
KAPPA=.04
MASS=4.
SIGMA_Q=.5
SIGMA_P=1/(2*SIGMA_Q)
OLD_ENERGIES=(0.,.875,1.,1.5,1.875,2.375)


def angular_density(y, rotated=False):
    position=y-pi if rotated else y
    return 2*(1+np.cos(position))**2/3


def mechanical_kernels(y, dc):
    # Endpoint Weyl displacement in interaction picture and intermediate area phase.
    momentum_phase=np.full_like(y,KAPPA*dc*T)
    translation=KAPPA*(dc*T*T/2-T*np.cos(y))/MASS
    triangle=dc**2*T**3/6+2*dc*T*np.sin(y)-T*(.5+np.cos(y)**2)
    return momentum_phase,translation,KAPPA**2*triangle/(2*MASS)


def numerical_force_integrals(y, dc):
    # Composite midpoint for all three quantities including the retarded phase.
    count=32768
    dt=T/count
    times=(np.arange(count)+.5)*dt
    w=dc+np.sin(y+times)
    cumulative=(np.cumsum(w)-w/2)*dt
    triangle=np.sum(w)*dt*np.sum((T-times)*w)*dt-np.sum(cumulative**2)*dt
    return (KAPPA*np.sum(w)*dt,KAPPA*np.dot(times,w)*dt/MASS,KAPPA**2*triangle/(2*MASS))


def probability_positive(mu, std):
    return .5+.5*np.fromiter((erf(x/(sqrt(2)*std)) for x in mu),dtype=float,count=len(mu))


def calculate(count):
    y=2*pi*np.arange(count)/count
    weight=angular_density(y)
    weights={"initial":weight,"rotated_pi":angular_density(y,True)}
    output={}
    for dc in (0,1):
        momentum,translation,phase=mechanical_kernels(y,dc)
        for test_angle in (0.,.36,pi,4.4):
            analytic=mechanical_kernels(np.array([test_angle]),dc)
            numeric=numerical_force_integrals(test_angle,dc)
            np.testing.assert_allclose([z[0] for z in analytic],numeric,atol=3e-9,rtol=3e-8)
        held={}
        for energy in OLD_ENERGIES:
            pointer={}
            for label,weight_here in weights.items():
                shift_x=energy*translation
                shift_q=shift_x-energy*momentum*T/MASS
                ppos=probability_positive(shift_x,SIGMA_Q)
                bare_pos=probability_positive(shift_q,hypot(SIGMA_Q,T*SIGMA_P/MASS))
                pointer[label]={"mean_final_Q":float(np.mean(weight_here*shift_q)),
                                "probability_final_Q_positive":float(np.mean(weight_here*bare_pos)),
                                "mean_compensated_position":float(np.mean(weight_here*shift_x)),
                                "probability_compensated_position_positive":float(np.mean(weight_here*ppos))}
            held[str(energy)]={"momentum_change":float(-energy*momentum[0]),"readouts":pointer}
        def coherence(phase_factor, exponent_factor):
            gaussian=(SIGMA_Q**2*momentum**2+SIGMA_P**2*translation**2)/2
            return np.mean(weight*np.exp(1j*phase_factor*phase-exponent_factor*gaussian))
        a,b=1.,.875
        shared=coherence(a*a-b*b,(a-b)**2)
        separate=coherence(a*a-b*b,a*a+b*b)
        single=coherence(a*a,a*a)
        output[str(dc)]={"registered_energies":held,"shared_two_clock_visibility":float(abs(shared)),
                         "separate_two_clock_visibility":float(abs(separate)),
                         "shared_matched_phase_return":float((1+shared.real)/2),
                         "separate_matched_phase_return":float((1+separate.real)/2),
                         "shared_and_separate_single_clock_visibility":float(abs(single))}
    return output


def compare(x,y,tol=2e-11):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x:
            compare(x[key],y[key],tol)
    else:
        np.testing.assert_allclose(x,y,atol=tol,rtol=tol)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=calculate(2048)
    compare(data,calculate(8192))
    path=Path(__file__).with_name("independent_results.json")
    if args.write:
        with path.open("x",encoding="utf-8") as dest:
            json.dump(data,dest,allow_nan=False,indent=2)
            dest.write("\n")
    else:
        compare(data,json.loads(path.read_text(encoding="utf-8")))
        print("3010 independent: zero-impulse pointer record, force integrals and joint-clock holdout verified")
