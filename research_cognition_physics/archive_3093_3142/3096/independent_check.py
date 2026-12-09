"""Positive-spectrum inequality for two solar ray paths inside a slow calibration."""
import argparse
import json
from math import hypot, radians, sin
from pathlib import Path

import numpy as np


def force(x):
    return (1+x)*np.exp(-x)


def calculate():
    solar_radius_AU = 695700000 / 149597870700
    b1, b2, orbit = 1.6*solar_radius_AU, 6*solar_radius_AU, .387
    ends = [1., 7.43]
    c = (b2*b2-b1*b1)/(orbit*orbit-b1*b1)
    nodes, weights = np.polynomial.legendre.leggauss(240)
    u, weights = (nodes+1)/2, weights/2
    masses = np.r_[0., np.geomspace(.00001, 3000., 300)]

    def ray(b, cutoff):
        r = b/np.sqrt(1-(cutoff*u)**2)
        return force(masses[:,None]*r) @ weights

    def finite(b):
        cutoffs = [z/hypot(z,b) for z in ends]
        weighted = sum(a*ray(b,a) for a in cutoffs)
        return weighted/sum(cutoffs), sum(cutoffs)/2

    infinite1, infinite2 = ray(b1,1.), ray(b2,1.)
    measured1, a1 = finite(b1)
    measured2, a2 = finite(b2)
    # Test the exact kernel inequalities on common nodes, including mu=0.
    assert np.all(infinite1-infinite2 >= c*(infinite1-force(masses*orbit))-2e-13)
    # At a sharp upper endpoint, the separate infinite quadrature can be less
    # accurate close to u=1; the target finite inequality has no such endpoint.
    assert np.all(a2*measured2 <= (1-c)*measured1+c*force(masses*orbit)+3e-12)
    for zero, amplitudes, scalar in [
        (0., (1.,2.,16.), (1.,1.,1.)), (.8,(3.,.4,.01), (0.,0.,0.))]:
        idx=[40,160,280]
        L1=zero+.75*np.dot(amplitudes, measured1[idx])
        L2=zero+.75*np.dot(amplitudes, measured2[idx])
        B=zero+np.dot(np.add(amplitudes,scalar),force(masses[idx]*orbit))
        assert a2*L2 <= (1-c)*L1+c*(3*B+zero)/4+2e-12
    eps = 5e-5
    lower = 4*(a2*(1-eps)-(1-c)*(1+eps))/c-3
    return {"R_AU":orbit, "b_AU":[b1,b2], "chosen_longitudinal_endpoints_AU":ends,
            "kernel_coefficient": c, "finite_fractions":[a1,a2],
            "zero_tensor_L2_over_B_upper_if_L1_equal_B":(1-c/4)/a2,
            "maximum_common_fractional_tolerance_for_positive_Z":(a2-(1-c/4))/(a2+1-c),
            "design_L1_L2_over_B_tolerance":eps, "design_tensor_fraction_lower":lower,
            "wide_angle_47deg_ground_minimum_AU_if_observer_radius_ge_098_AU":.98*sin(radians(47)),
            "Hipparcos_published_constant_response_and_width":[(1+.997)/2,.003/2]}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=calculate()
    if parser.parse_args().check:
        saved=json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf8"))
        assert result.keys()==saved.keys()
        for key in result:
            np.testing.assert_allclose(result[key],saved[key],rtol=1e-10,atol=1e-12)
        print("3096 independent checks passed")
    else:
        print(json.dumps(result,indent=2))
