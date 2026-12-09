"""Two-port gravitational phase of one complete autonomous transport window."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def transfer(couplings,d,angular_time,detuning):
    # Endpoint evolution at the fully calibrated arrival. A vanishing branch is dark.
    shift=d+detuning/2
    w=np.sqrt(np.array(couplings)**2+shift**2)
    ratio=np.divide(shift,w,out=np.zeros_like(w),where=w!=0)
    endpoint=np.exp(-1j*shift*angular_time)*(np.cos(w*angular_time)+1j*ratio*np.sin(w*angular_time))
    return (endpoint[0]-endpoint[1])/2


def exterior_difference(m1,m2,a,b,r):
    # Rationalized potential difference for b and a to avoid subtracting monopoles.
    total=0
    for mass,frac in ((m1,m2/(m1+m2)),(m2,m1/(m1+m2))):
        db=math.hypot(r,frac*b)
        da=math.hypot(r,frac*a)
        total+=mass*frac**2*(b*b-a*a)/(da*db*(da+db))
    return 6.67430e-11*total


def run(_):
    angular_time=9*math.pi/2
    am=[]
    av=[]
    for l_sq,d in (([4.,0.],0.),([80/27,28/27],4/9)):
        couplings=np.sqrt(l_sq)
        def amplitude(g):
            return transfer(couplings,d,angular_time,g)/transfer(couplings,d,angular_time,0.)
        delta=1e-5
        slope=np.angle(amplitude(delta)/amplitude(-delta))/(2*delta)
        am.append([float(abs(amplitude(.02))**2),float(np.angle(amplitude(.02)))])
        av.append(-slope/angular_time)
    assert np.allclose(av,[1/4,711/1600],atol=1e-9)
    assert math.isclose(av[1]-av[0],311/1600,rel_tol=1e-8)
    m=1.443e-25
    a,b,r = 3e-6,1.5e-6,30e-6
    dphi=exterior_difference(m,49*m,a,b,r)
    farther=exterior_difference(m,49*m,a,b,2*r)
    assert exterior_difference(m,49*m,a,a,r)==0 and dphi<0
    seconds=angular_time/(2*math.pi*2500)
    factor=2*math.pi*4e14*seconds/299792458**2
    return {"time_average_arm_weights_zero_and_nonzero":[round(float(v),10) for v in av],
            "ramsey_overlap_squared_and_phase_at_design_detuning_0p02":am,
            "potential_arm_minus_end_m2_s2":dphi,"farther_to_nearer_phase_ratio":farther/dphi,
            "predicted_relative_clock_phase_rad_nonzero_minus_zero":-factor*dphi*311/1600,
            "time_of_transfer_s":seconds}

def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(None)
    if args.check:
        verify(result, json.loads((HERE/"independent_results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
