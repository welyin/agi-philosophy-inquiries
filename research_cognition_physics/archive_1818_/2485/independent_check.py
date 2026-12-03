"""Finite two-cut, one Gaussian current witness.  Set c=hbar=1, u0=1."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def entropy_binary(p):
    return -p*math.log(p) - (1-p)*math.log1p(-p)


def quadrature(order, length):
    # Exact log-coordinate autocorrelation of the compact detector profile.
    k = math.pi/length
    width = 2*length
    nodes, weights = np.polynomial.legendre.leggauss(order)
    t = (nodes+1)*width/2
    a = k*t
    delta = ((width-t)*2*np.sin(a/2)**2 + 3*(t-np.sin(a)/k))/k**2
    em = np.exp(-t)
    density = em/np.expm1(-t)**2 + em/(1+em)**2
    integral = width/2*np.dot(weights,delta*density)
    tail = 3*width/k**2*(1/math.expm1(width)+1/(math.exp(width)+1))
    return (integral+tail)/(2*math.pi)


def summary():
    a,length = .1,15.
    k = math.pi/length
    upper_u = math.exp(2*length)
    separation = 2*upper_u
    kinetic = a*a*k*k*(-math.expm1(-2*length))*(1+1/(1+4*k*k))/2
    k_right = 2*math.pi*a*a*k*k*length
    variance_bound = math.pi*length/4
    # Check the analytic derivative-norm upper bound without a discretized field state.
    var = quadrature(96,length)
    assert abs(var-quadrature(48,length)) < 1e-10
    assert 0 < var < variance_bound
    shift = a*length
    output = {}
    for key,v in [("analytic_upper_variance",variance_bound),("integrated_variance",var)]:
        e = .5*math.erfc(shift/math.sqrt(2*v))
        info = math.log(2)-entropy_binary(e)
        assert info > k_right
        output[key] = {"vacuum_variance":v, "one_bit_error":e,
                       "large_cut_information_lower_nat":info,
                       "label_information_gap_lower_nat":info-k_right}
    result = {"L":length,"A":a,"pulse_support_u_over_u0":[1.,upper_u],
              "small_cut":0.,"large_cut_u_over_u0":-separation,
              "integrated_null_energy_times_u0":kinetic,"K_small_coherent":k_right,
              "K_large_minus_small":2*math.pi*separation*kinetic,
              "current_mean_positive":shift,"two_cut_witnesses":output}
    def stable(value):
        if isinstance(value,dict):
            return {key:stable(val) for key,val in value.items()}
        if isinstance(value,list):
            return [stable(v) for v in value]
        if isinstance(value,float):
            return float(format(value,".12g"))
        return value
    return stable(result)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    blob=(json.dumps(summary(),indent=2,sort_keys=True)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        assert path.read_bytes()==blob, "stored independent results differ"
    else:
        path.write_bytes(blob)
    print("2485 independent "+hashlib.sha256(blob).hexdigest()[:12])
