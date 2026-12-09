"""Two real junction sliders invisible to all unloaded two-ended measurements."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


MASS = 1.0
SLIDER = .1
LOAD = .06
RATIO_HALF = .005
LOAD_HALF = .001
MATRIX_REL = .002
FREQ_READ = .003
PULSE_AMP = .01
OMEGA = 2.4
WINDOW = .1
DELAY = .2
POSITION_READ = .0002


def matrices(lft,rgt):
    weights = np.array([lft/2,(lft+rgt)/2,rgt/2])
    incidence = np.array([[-1.,1.,0.],[0.,-1.,1.]])
    k = np.diag(weights*MASS**2)+incidence.T @ np.diag([1/lft,1/rgt]) @ incidence
    return weights,k


def ratios(lft,rgt,rule):
    theta = math.pi/4-rule*(math.pi/3)*(rgt-lft)/(rgt+lft)
    return np.sqrt(2.)*np.array([np.cos(theta),np.sin(theta)])


def modes(m,k):
    return np.linalg.eigh(k/np.sqrt(np.outer(m,m)))


def held_spectrum(m,k,extra):
    mload = m.copy()
    mload[1] += extra
    val,_ = modes(mload[1:],k[1:,1:])
    return np.sqrt(val)


def local_pulse(m,k):
    val,v = modes(m[1:],k[1:,1:])
    freq = np.sqrt(val)
    couplings = v.T @ (-k[1:,0]/np.sqrt(m[1:]))
    duration = 2*np.pi/OMEGA

    def rect(omega):
        return duration*np.exp(-.5j*omega*duration)*np.sinc(omega*duration/(2*np.pi))

    spectrum = PULSE_AMP*(rect(freq)-(rect(freq+OMEGA)+rect(freq-OMEGA))/2)
    amp = couplings*spectrum*np.exp(1j*freq*(duration+DELAY))
    position = v @ (amp.imag/freq*np.sinc(freq*WINDOW/(2*np.pi)))/np.sqrt(m[1:])
    instant_pos = v @ (amp.imag/freq)/np.sqrt(m[1:])
    velocity = v @ amp.real/np.sqrt(m[1:])
    work = np.sum(abs(amp)**2)/2
    assert abs(work-(np.dot(m[1:],velocity**2)+instant_pos @ k[1:,1:] @ instant_pos)/2) < 1e-15
    return position,instant_pos,velocity,float(work)


def one_order(lft,rgt):
    m,k = matrices(lft,rgt)
    assert m[1] > 2*SLIDER
    mean,x,velocity,work = local_pulse(m,k)
    rows = {}
    for rule in (0,1):
        r = ratios(lft,rgt,rule)
        assert abs(r @ r-2) < 1.e-13
        stationary_mass = m[1]-2*SLIDER
        junction_mass = stationary_mass+SLIDER*(r@r)
        assert abs(junction_mass-m[1]) < 1e-14
        # Same payload and spring anchored at the junction; the added puck has no spring.
        eig = held_spectrum(m,k,LOAD*r[0]**2)
        lower = held_spectrum((1+MATRIX_REL)*m,(1-MATRIX_REL)*k,
                              (LOAD+LOAD_HALF)*(abs(r[0])+RATIO_HALF)**2)-FREQ_READ
        upper = held_spectrum((1-MATRIX_REL)*m,(1+MATRIX_REL)*k,
                              (LOAD-LOAD_HALF)*(abs(r[0])-RATIO_HALF)**2)+FREQ_READ
        # Conditional geometric read: mean junction mark supplied independently.
        motion_bound = 2*POSITION_READ + 2*RATIO_HALF*(abs(mean[0])+POSITION_READ)
        motion_bound += abs(r[0]-r[1])*POSITION_READ
        diff = (r[0]-r[1])*mean[0]
        rows[str(rule)] = {"ratios":r.tolist(), "junction_effective_mass":junction_mass,
            "mean_slider_coordinates":(r*mean[0]).tolist(),
            "conditional_difference_box":[diff-motion_bound,diff+motion_bound],
            "instant_slider_energies":(SLIDER*r**2*(velocity[0]**2+x[0]**2)/2).tolist(),
            "loaded_modes":eig.tolist(),"observed_loaded_boxes":np.column_stack((lower,upper)).tolist()}
    a,b = [rows[str(i)]["observed_loaded_boxes"][1] for i in (0,1)]
    assert max(b[0]-a[1],a[0]-b[1]) > 0
    return {"raw_held_modes":held_spectrum(m,k,0).tolist(),"pulse_total_work":work,
            "mean_junction_coordinate":mean[0],"mean_right_end_coordinate":mean[1],
            "models":rows,"high_mode_box_gap":max(b[0]-a[1],a[0]-b[1])}


def inverse_load_check():
    m,k = matrices(.25,.75)
    true = ratios(.25,.75,1)[0]**2
    observed = held_spectrum(m,k,LOAD*true)[1]

    def edge(x,high):
        side = 1 if high else -1
        return held_spectrum(m*(1-side*MATRIX_REL),k*(1+side*MATRIX_REL),
                             (LOAD-side*LOAD_HALF)*x)[1]

    def solve(y,high):
        lo,hi = 0.,2.
        if edge(hi,high)>=y:
            return hi
        if edge(lo,high)<=y:
            return lo
        for _ in range(60):
            mid = (hi+lo)/2
            if edge(mid,high)>y:
                lo=mid
            else:
                hi=mid
        return (lo+hi)/2

    interval = [solve(observed+FREQ_READ,False),solve(observed-FREQ_READ,True)]
    opposite = [2-interval[1],2-interval[0]]
    assert interval[0]>1 and interval[0]<true<interval[1]
    # Outwardly round inverted bounds before using them as a new prospective input.
    opposite = [max(0.,math.floor(1.e8*opposite[0])/1.e8),
                min(2.,math.ceil(1.e8*opposite[1])/1.e8)]
    low = held_spectrum((1+MATRIX_REL)*m,(1-MATRIX_REL)*k,
                        (.12+LOAD_HALF)*opposite[1])-FREQ_READ
    high = held_spectrum((1-MATRIX_REL)*m,(1+MATRIX_REL)*k,
                         (.12-LOAD_HALF)*opposite[0])+FREQ_READ
    common_slider_high = held_spectrum((1-MATRIX_REL)*m,(1+MATRIX_REL)*k,
                                        (.12-LOAD_HALF)*(1-RATIO_HALF)**2)[1]+FREQ_READ
    assert low[1]>common_slider_high
    return {"first_loaded_high_synthetic_observation":observed,
            "mass_squared_lever_ratio_interval":interval,
            "opposite_slider_squared_ratio_outward":opposite,
            "second_puck_mass":.12,
            "untrained_opposite_slider_observed_frequency_boxes":np.column_stack((low,high)).tolist(),
            "opposite_high_with_equal_slider_upper":common_slider_high,
            "second_read_gap":low[1]-common_slider_high}


def calculate():
    for ell in (.25,.5,.75):
        yminus = MASS**2+4/ell**2
        yzero = MASS**2+2/ell**2
        yplus = MASS**2
        assert abs((2*yzero-yplus-yminus)/(yplus-yminus)) < 1.e-12
    return {"inputs":{"cell_lengths":[.25,.75],"mass_frequency":MASS,"two_slider_masses":SLIDER,
                      "extra_puck":LOAD,"test_mass_halfwidth":LOAD_HALF,
                      "matrix_relative_halfwidth":MATRIX_REL,"lever_ratio_halfwidth":RATIO_HALF,
                      "loaded_frequency_resolution":FREQ_READ,"displacement_read_halfwidth":POSITION_READ,
                      "source_amplitude":PULSE_AMP,"source_frequency":OMEGA,
                      "window_after_source_end":DELAY,"window_width":WINDOW},
            "forward":one_order(.25,.75),"reversed":one_order(.75,.25),
            "single_calibration_predicts_opposite_slider":inverse_load_check()}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1.e-10,atol=1.e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--write",action="store_true")
    g.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = calculate()
    path = Path(__file__).with_name("independent_results.json")
    if args.write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("3035 junction identity, actual field work and calibrated load reproduced")
