"""Audit the shape force and the missing optical strength of a local double-delta bond."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def pole(gamma, length, parity):
    if parity == -1 and gamma * length <= 1:
        raise ValueError("the odd bound state has reached the continuum")
    lo, hi = (gamma, 2*gamma) if parity == 1 else (0., gamma)
    for unused in range(110):
        value = (lo + hi) / 2
        residual = -gamma*math.expm1(-value*length)-value if parity == -1 else (
            gamma*(1+math.exp(-value*length))-value)
        if residual > 0:
            lo = value
        else:
            hi = value
    return (lo + hi) / 2


def energy(gamma, length, parity):
    return -.5 * pole(gamma, length, parity)**2


def shape_force(gamma, length, parity):
    bound = pole(gamma, length, parity)
    tail = parity * gamma * math.exp(-bound*length)
    return -tail * bound**2 / (1 + length*tail)


def first_moment(gamma, length, order):
    # Split the integral at actual wells. Reflect the answer about x=0.
    even = pole(gamma,length,1)
    odd = pole(gamma,length,-1)
    cutoff = length/2 + 25/min(even,odd)
    nodes, weights = np.polynomial.legendre.leggauss(order)

    def wave(x, decay, sign):
        overlap = np.exp(-decay*length) * (length+1/decay)
        norm = 1/math.sqrt(2/decay+sign*2*overlap)
        return norm*(np.exp(-decay*np.abs(x-length/2))+sign*np.exp(-decay*(x+length/2)))

    moment = 0.
    for left,right in [(0.,length/2),(length/2,cutoff)]:
        x = (right+left)/2+(right-left)/2*nodes
        moment += (right-left)*np.dot(weights, x*wave(x,even,1)*wave(x,odd,-1))
    return float(moment)


def readout(gamma, length):
    lower, upper = [energy(gamma, length, sign) for sign in (1,-1)]
    gap = upper-lower
    forces = [shape_force(gamma,length,sign) for sign in (1,-1)]
    for s, analytic in zip((1,-1),forces):
        h = 1e-5
        fd = -(energy(gamma,length+h,s)-energy(gamma,length-h,s))/(2*h)
        assert abs(analytic-fd) < 5e-10
    moment = first_moment(gamma,length,72)
    assert abs(moment-first_moment(gamma,length,48)) < 2e-11
    strength = 2*gap*moment**2
    assert 0 < strength < 1
    return {"separation": length, "even_and_odd_energies": [lower,upper], "gap": gap,
            "signed_forces_on_separation": forces,
            "negative_logarithmic_tunnel_slope": length*(forces[1]-forces[0])/gap,
            "dipole_length": moment, "doublet_oscillator_strength": strength,
            "continuum_oscillator_strength": 1-strength,
            "omitted_static_polarizability_over_doublet_upper_bound":
                (1-strength)/strength*(gap/abs(lower))**2}


def run():
    # Model design: m=hbar=1 and a separately calibrated single-well bound energy -0.5.
    gamma = math.sqrt(2*.5)
    reads = [readout(gamma,L) for L in (2.,3.,4.,6.)]
    for res in reads:
        assert res["signed_forces_on_separation"][0] < 0 < res["signed_forces_on_separation"][1]
    return {"units": "hbar=m=1; signed forces conjugate to physical spacing L",
            "one_well_binding_energy": -.5, "odd_binding_threshold_separation": 1/gamma,
            "new_geometry_reads": reads}


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            compare(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y):
            compare(a,b)
    elif isinstance(x,float):
        assert math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-12)
    else:
        assert x==y


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run()
    if parser.parse_args().check:
        compare(result,json.loads((HERE/"independent_results.json").read_bytes()))
        print("3119 spectrum, opposite forces and missing optical sum verified")
    else:
        print(json.dumps(result,ensure_ascii=False,indent=2))
