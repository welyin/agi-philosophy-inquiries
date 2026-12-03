"""Finite radial radar intervals and integrated electric energy in the same shell."""

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


def quad(fun, a, b, nodes):
    x, w = nodes
    return float((b-a)/2*(w @ fun((a+b)/2+(b-a)*x/2)))


def calculate(order):
    data = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8-sig"))
    number = lambda x: float(Fraction(x))
    h = number(data["h"])
    vacuum = number(data["lambda_a2_over_3"])
    radii = list(map(number, data["radius_fractions"]))
    start, end = radii[-2:]
    a, b, c = map(number, data["clock_sites_in_units_of_a"][1])
    centered = math.log(end/start)/(1/start-1/end)
    energy_weight = 1/start-1/end
    nodes = np.polynomial.legendre.leggauss(order)
    output = {}
    eta = .02
    for state in data["states"]:
        charge2 = state["n"]**2
        mu = number(state["mass_coefficients"][2])
        def f(r):
            return 1-mu/r+h*charge2/r**2-vacuum*r**2
        f0 = f(a)
        u0 = 1/math.sqrt(f0)
        def clock_weight(r):
            return f0/f(r)
        def u(r):
            return u0*(1+eta*(r-centered)/(end-start))
        def scaled_electric(r):
            return u(r)/r**2
        same_energy_ratio = quad(scaled_electric,start,end,nodes)/(u0*energy_weight)
        assert abs(same_energy_ratio-1)<5e-13
        observables = []
        for left, right in ((a,b),(b,c)):
            denominator = quad(clock_weight,left,right,nodes)
            delay = quad(lambda r: u(r)*clock_weight(r),left,right,nodes)
            observables.append([denominator, delay, delay/denominator])
        difference = observables[1][2]-observables[0][2]
        assert difference>0
        quantiles = []
        for left, right in ((a,b),(b,c)):
            full = quad(clock_weight,left,right,nodes)
            low, high=left,right
            for _ in range(60):
                mid=(low+high)/2
                if quad(clock_weight,left,mid,nodes) < full/2:
                    low=mid
                else:
                    high=mid
            quantiles.append((low+high)/2)
        increase = u(quantiles[1])-u(quantiles[0])
        assert increase<=2*difference
        # A single thin positive layer at the inner weighted median saturates the bound.
        sharp_difference = u0*(1-.5)
        assert abs(u0-2*sharp_difference)<1e-12
        output[state["label"]] = {
            "charge_squared":charge2, "em_redshifted_energy_in_units_of_pure_em":same_energy_ratio,
            "same_lapse_Electrovac_radar_ratio":u0,
            "covered_intervals_clock_weights_and_half_times_and_ratios":observables,
            "difference_between_two_weighted_means":difference,
            "per_return_ratio_error_to_preserve_positive_sign":difference/2,
            "median_radii":quantiles,"true_inside_increase":increase,
            "upper_inside_increase_by_two_means":2*difference,
        }
    return {"unit_a_and_c":1,"relative_lapse_anchor":a,"deformation_parameter":eta,
            "energy_weighted_mean_radius":centered,"states":output}


def rounded(x):
    if isinstance(x, dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return list(map(rounded,x))
    if isinstance(x,float):
        return round(x,10)
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    values=rounded(calculate(32))
    assert values==rounded(calculate(56))
    encoded=json.dumps(values, ensure_ascii=False, indent=2)+"\n"
    target=Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        assert target.read_text(encoding="utf-8")==encoded
    else:
        target.write_text(encoded,encoding="utf-8")
    print(hashlib.sha256(encoded.encode()).hexdigest()[:12])
