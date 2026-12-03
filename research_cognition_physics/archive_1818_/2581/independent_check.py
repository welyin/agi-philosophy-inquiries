"""Early Rindler-horizon vacuum correlations for a compact momentum kick, R=1."""

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


D = 1.2
TUBE = .00001


def normalization_and_variance():
    # int_0^1 r^2(1-r^2)^4 dr, and equal-time vacuum double integral.
    radial = sum(Fraction((-1)**i*math.comb(4,i), 3+2*i) for i in range(5))
    norm2 = 1/(4*math.pi*float(radial))
    coefficients = (1,-2,1)
    jlog = [sum(Fraction(1,2*k+1) for k in range(j+1))/(j+1) for j in range(3)]
    variance = 4*norm2*float(sum(Fraction(a*b,4+2*i+2*j)*jlog[j]
                                 for i,a in enumerate(coefficients)
                                 for j,b in enumerate(coefficients)))
    assert math.isclose(variance,77/(120*math.pi),rel_tol=1e-12)
    return math.sqrt(norm2), variance


def covariance(t, order, norm):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    radius = ((1+nodes)/2)[:,None]
    mu = nodes[None,:]
    delta_s = D**2-2*D*t+radius**2+2*(D-t)*radius*mu
    assert np.min(delta_s)>0
    integrand = (radius**2*norm*(1-radius**2)**2*(D+radius*mu)
                 / (math.pi*delta_s**2))
    return float((weights/2) @ integrand @ weights)


def tube_factors(t):
    # |dt|<=e,  e<=x-t<=2e, |y_perp|<=e, in units R=1.
    e = TUBE
    source_min = D-1
    s_min = source_min*(source_min-2*t)
    variation = 2*(D+1)*3*e + 4*(t+e)*e + 4*e**2 + 2*e + e**2
    rel = variation/s_min
    assert 0 < rel < 1 and 2*(t+e)+2*e < source_min
    return (1-2*e/source_min)/(1+rel)**2, 1/(1-rel)**2


def run():
    norm, v_x = normalization_and_variance()
    amplitude = math.sqrt(77/(16*math.pi))
    overlap = math.exp(-2*amplitude**2*v_x)
    rows = []
    for t in (.02,.07):
        c = covariance(t, 128, norm)
        assert abs(c-covariance(t, 96, norm))<1e-11
        lower,upper=tube_factors(t)
        scale = 4*amplitude**2*c**2*overlap
        plus,minus = -scale/(1+overlap),scale/(1-overlap)
        assert abs((1+overlap)*plus + (1-overlap)*minus)<1e-12
        rows.append({"horizon_time_R":t,"vacuum_covariance":round(c,10),
                     "conditional_early_null_stress_X_plus_minus":[round(plus,10),round(minus,10)],
                     "positive_tube_covariance_bounds":[round(c*lower,10),round(c*upper,10)]})
    assert rows[0]["positive_tube_covariance_bounds"][1] < rows[1]["positive_tube_covariance_bounds"][0]
    return {"round":2581,"source_normalization_R1":round(norm,10),
            "vacuum_var_phi_f":round(v_x,10),"label_overlap":round(overlap,10),
            "X_measurement_plus_minus_probabilities":[round((1+overlap)/2,10),round((1-overlap)/2,10)],
            "reference_length":1,"tube_radius_and_time_halfwidth":TUBE,
            "calibrated_dimensionless_kick":round(amplitude,10),"rows":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    content=(json.dumps(run(),indent=2)+"\n").encode()
    out=Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        if out.read_bytes()!=content:
            raise SystemExit("independent 2581 mismatch")
    else:
        out.write_bytes(content)
    print("2581 independent",hashlib.sha256(content).hexdigest()[:12])
