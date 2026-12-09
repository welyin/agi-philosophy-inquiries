"""Cross-susceptibility of gapped onsite neutral oscillators, using on-shell frequencies."""
import argparse
import json
from itertools import product
from math import cos, pi, sin
from pathlib import Path

import numpy as np


def oscillator_transfer(frequencies, weights, nu):
    return float(weights @ (1/(1-(nu/frequencies)**2)))


def solve_mechanics(frequencies, weights, nu):
    # Two degenerate, independent real coordinates at each resonance. Each
    # isolated input has the same oscillator strengths for every sample.
    a=np.column_stack((frequencies, np.zeros_like(frequencies)))
    b=frequencies[:,None]*np.column_stack((weights,np.sqrt(np.maximum(0.,1-weights**2))))
    stiffness=frequencies[:,None]**2-nu**2
    return np.array([[np.sum(i*j/stiffness) for j in (a,b)] for i in (a,b)])


def positive_envelope(nu1,nu2,f0,f1,min_freq,max_freq):
    low,high=[1/(1-(nu1/f)**2) for f in (max_freq,min_freq)]
    ratio=(nu2/nu1)**2
    def transform(z):
        return z/(ratio+(1-ratio)*z)
    mean=f1/f0
    assert low < mean < high
    frac=(mean-low)/(high-low)
    lower=f0*transform(mean)
    upper=f0*((1-frac)*transform(low)+frac*transform(high))
    # Saturating media: one real resonance, or two real endpoint resonances.
    effective=nu1/np.sqrt(1-1/mean)
    assert np.isclose(oscillator_transfer(np.array([effective]),np.array([f0]),nu2),lower)
    assert np.isclose(oscillator_transfer(np.array([max_freq,min_freq]),
                      np.array([1-frac,frac])*f0,nu2),upper)
    return lower,upper,float(effective),frac


def calculate():
    nu1=2*sin(14*pi/96)-2*sin(4*pi/96)
    nu2=4*sin(pi/16)
    freqs=np.array([1.,1.5,2.5])
    weights=np.array([.2,.3,.3])
    read0=oscillator_transfer(freqs,weights,0.)
    read1=oscillator_transfer(freqs,weights,nu1)
    lower,upper,effective,floor_fraction=positive_envelope(nu1,nu2,read0,read1,1.,2.5)
    boxes=[positive_envelope(nu1,nu2,read0+x,read1+y,1.,2.5)[:2]
           for x,y in product((-.002,.002),repeat=2)]
    # Orthogonal to measured vectors at frequencies zero and nu1.
    z=1/(1-(nu1/freqs)**2)
    variable=np.cross(np.ones(3),z)
    variable/=max(abs(variable))
    if variable[0]<0:
        variable=-variable
    # Enforce the measured autocorrelations |w_i|<=1 for each independent mode.
    left,right=-np.inf,np.inf
    for w,n in zip(weights,variable):
        a,b=sorted([(-1-w)/n,(1-w)/n])
        left,right=max(left,a),min(right,b)
    osc=[]
    for t in (left,0.,right):
        w=weights+t*variable
        assert max(abs(w))<=1+1e-14
        low_q=solve_mechanics(freqs,w,0.)
        first=solve_mechanics(freqs,w,nu1)
        target=solve_mechanics(freqs,w,nu2)
        for nu,response in zip([0.,nu1,nu2],[low_q,first,target]):
            assert np.isclose(response[0,1],oscillator_transfer(freqs,w,nu))
            assert np.isclose(response[0,0],response[1,1])
            assert np.isclose(response[0,0],sum(1/(1-(nu/freqs)**2)))
        assert np.isclose(low_q[0,1],read0) and np.isclose(first[0,1],read1)
        osc.append({"cross_static_weights":w.tolist(),"third_cross":target[0,1],
                    "third_auto_either_port":target[0,0],"second_mode_joint_force_oscillator_strengths":
                        [2*(1+w[1]),2*(1-w[1])]})
    assert osc[-1]["third_cross"]>upper+.06
    q=pi/8
    mass=nu2/2
    e2=sin(q)**2+(mass+.65*(1-cos(q)))**2
    kernel=2*sin(q)/e2
    def strength(coefficient):
        return (1+2*mass*sin(q)*coefficient/kernel)**2
    bandwidth=.0005
    bound_derivative=2*(nu2+bandwidth)*3/(1-(nu2+bandwidth)**2)**2
    return {"frequencies":[0.,nu1,nu2],"nu_squared":[nu1**2,nu2**2],"aux_frequency_range":[1.,2.5],
            "synthetic_cross_readouts":[read0,read1],"aligned_sharp_bounds_at_annihilation":[lower,upper],
            "attaining_single_frequency":effective,"attaining_fraction_at_min_frequency":floor_fraction,
            "aligned_bounds_with_0.002_errors":[min(b[0] for b in boxes),max(b[1] for b in boxes)],
            "gapped_passive_designs":osc,"finite_signed_strength_limits_for_three_measured_auto_peaks":
                  sorted([osc[0]["third_cross"],osc[-1]["third_cross"]]),
            "annihilation_strength_relative_to_minimal":{"aligned":[strength(lower),strength(upper)],
                  "opposite_sign_example":strength(osc[-1]["third_cross"])},
            "accepted_target_frequency_halfwidth":bandwidth,
            "absolute_max_smearing_error_for_sum_abs_weights_le_3":bandwidth*bound_derivative}


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(x) for x in value]
    return float(f"{value:.12g}") if isinstance(value,(float,np.floating)) else value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=clean(calculate())
    dest=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert values==json.loads(dest.read_text(encoding="utf-8"))
        print("3266 independent check passed")
    else:
        dest.write_text(json.dumps(values,indent=2)+"\n",encoding="utf-8")

