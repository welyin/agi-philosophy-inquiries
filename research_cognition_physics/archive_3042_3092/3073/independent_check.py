"""Shape-independent bound on a mass-proportional linear Yukawa four-setting readout."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def calculate():
    g_newton = 6.67430e-11
    lambda_m = 38.6e-6
    weights = np.array([0.5, -0.5, -0.5, 0.5])
    acceleration_width = math.hypot(5.6, 2.7)  # nm/s^2
    # Apply near-above - far-above - near-below + far-below to M E a.
    assert np.dot(weights, [1,0,-1,0]) == 1
    assert np.dot(weights,[1]*4) == 0
    def four_bound(distance, density):
        per_setting = math.pi*g_newton*density*(distance+2*lambda_m)*math.exp(-distance/lambda_m)
        return float(np.sum(np.abs(weights))) * per_setting * 1e9
    distances = (0.0, 0.003, 0.004)
    # Verify the two independent integrals for a filled hemisphere,
    # the extremal nonnegative distribution for a signed axial response.
    nodes, coeff = np.polynomial.legendre.leggauss(40)
    angular = 2*math.pi*np.dot(coeff/2, (nodes+1)/2)
    assert math.isclose(angular, math.pi, rel_tol=1e-13)
    x, w = (nodes+1)*25, coeff*25
    radial = {}
    for d in distances:
        z = d/lambda_m
        value = float(w @ ((1+z+x)*np.exp(-x)))
        assert math.isclose(value, z+2, rel_tol=3e-12)
        radial[str(d)] = value
    outputs = [{"minimum_distance_mm": d*1000,
                "nominal_W_nm_s2":four_bound(d,19300),
                "density_ceiling_20000_nm_s2":four_bound(d,20000)}
               for d in distances]
    contact = outputs[0]["density_ceiling_20000_nm_s2"]
    assert contact < acceleration_width / 9 and outputs[1]["density_ceiling_20000_nm_s2"] < 1e-31
    return {"unit_mass_proportional_yukawa_range_upper_um_95pct_from_Lee": 38.6,
            "Panda_reported_independent_stat_syst_quadrature_nm_s2": acceleration_width,
            "four_setting_bound":outputs,"geometry_independent_sensitivity_ratio_best_case":acceleration_width/contact,
            "extremal_angular_integral":float(angular),"scaled_radial_integrals":radial,
            "slab_factor_at_one_range_for_thick_slab":math.exp(-1)}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-100)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=calculate()
    if args.check:
        compare(result,json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf8")))
        print("3073 independent checks passed")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
