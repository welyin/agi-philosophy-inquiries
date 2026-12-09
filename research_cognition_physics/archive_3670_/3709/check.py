"""Uniform PV remainder and hot-minus-cold bounds for a passive E1 spectrum."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
NORM = math.pi**4 / 15
M2 = math.factorial(5) * math.pi**6 / (945 * NORM)
M4 = math.factorial(7) * math.pi**8 / (9450 * NORM)


def remainder_bound(y):
    b, a = y / 2, y - 1
    assert b > 6
    # Integral of x**6 exp(-x) from b to infinity, times a Planck correction.
    tail6 = (math.factorial(6) * sum(b**j / math.factorial(j) for j in range(7))
             * math.exp(-b) / (-math.expm1(-b)))
    slope = (8/a + 1/(-math.expm1(-a))) * a**6 / math.expm1(a)
    return 4*M4/(3*y**4) + (tail6 + 2*slope)/(NORM*y**2)


def pv_sample(y):
    nodes, weights = np.polynomial.legendre.leggauss(64)
    upper = max(110., y+28.)
    at_pole = y**3/math.expm1(y)
    edges = sorted({0., 5., 15., y-2., y, y+2., upper})
    value = 0.
    for a,b in zip(edges,edges[1:]):
        x = (a+b)/2 + (b-a)*nodes/2
        regular = (x**3/np.expm1(x)-at_pole)*y**2/((y-x)*(y+x))
        value += (b-a)*np.dot(weights,regular)/2
    pv_constant = at_pole*y*math.log((upper+y)/(upper-y))/2
    return float((value+pv_constant)/NORM)


def calculate(p):
    old = json.loads((HERE/p["previous_material"]).read_text(encoding="utf8"))
    H, C = old["source_temperature_K"], old["ambient_K"]
    q = C/H
    by_species = {}
    for name, gap in p["conservative_minimum_E1_wavenumber_per_cm"].items():
        y = gap*p["hc_over_k_K_cm"]/H
        eps = (remainder_bound(y) + q**4*remainder_bound(y/q))/(1-q**4)
        lead = M2*(1-q**6)/(y**2*(1-q**4))
        bound = [1-eps,1+lead+eps]
        points = []
        for m in p["test_single_line_y_multipliers"]:
            u = m*y
            h,c = pv_sample(u),pv_sample(u/q)
            for v, val in [(u,h),(u/q,c)]:
                assert abs(val-1-M2/v**2) <= remainder_bound(v)
            actual = (h-q**4*c)/(1-q**4)
            assert bound[0] <= actual <= bound[1]
            points.append(actual)
        by_species[name] = {"minimum_y_at_hot_source":y,"linear_term_upper":lead,
                            "absolute_remainder_bound":eps,"thermal_force_multiplier":bound,
                            "test_single_line_multipliers":points}
    cs = by_species["Cs"]["thermal_force_multiplier"]
    k = by_species["K"]["thermal_force_multiplier"]
    change = [k[0]/cs[1],k[1]/cs[0]]
    assert max(abs(x-1) for x in change) < p["relative_ground_transfer_budget"]
    static = old["K_ground_volume_A3"][0]/old["Cs_ground_volume_A3"][0]*old["Cs133_mass_u"]/old["K39_mass_u"]
    return {"species":by_species,"K_over_Cs_relative_to_static":change,
            "K_over_Cs_given_nominal_static_materials":[static*v for v in change]}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            verify(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=2e-12,atol=1e-15)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    if args.check:
        verify(out,json.loads((HERE/"results.json").read_text(encoding="utf8")))
        print("3709 full thermal spectrum, positive measure and force transfer checked")
    else:
        print(json.dumps(out,indent=2))
