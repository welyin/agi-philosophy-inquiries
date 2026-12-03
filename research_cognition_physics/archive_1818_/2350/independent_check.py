"""Finite two-station radar degeneracy in an outward-radiating spherical metric."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
EPS = 0.04


def F(u, r):
    return 1 - (1 - .1*np.tanh(u)) / r


def bump(r):
    t = (r-2)/2
    if not 0 < t < 1:
        return 0., 0.
    h = t * (1-t)
    return 256*h**4, 512*h**3*(1-2*t)


def B(u, r):
    h, hp = bump(r)
    return F(u,r) / F(u-EPS*h,r) - .5*EPS*F(u,r)*hp


def inward(start, target, changed, segments=800):
    def slope(value, r):
        return -2 * (B(value,r) if changed else 1.) / F(value,r)
    dr = (target-4)/segments
    u = start
    for i in range(segments):
        r = 4 + dr*i
        k1 = slope(u, r)
        k2 = slope(u+dr*k1/2, r+dr/2)
        k3 = slope(u+dr*k2/2, r+dr/2)
        k4 = slope(u+dr*k3, r+dr)
        u += dr*(k1+2*k2+2*k3+k4)/6
    return u


def mass(u, r, changed):
    b = B(u,r) if changed else 1.
    return .5*r*(1-F(u,r)/b**2)


def calculate():
    nodes, weights = np.polynomial.legendre.leggauss(64)
    def integral(f, a, b):
        return float(np.dot(weights,f(.5*(b-a)*nodes+.5*(a+b)))*.5*(b-a))
    clocks = {}
    for ustart in [-6.,-4.,-2.]:
        outputs = {}
        for radius in (2.,3.):
            base = inward(ustart, radius, False)
            test = inward(ustart, radius, True)
            assert abs((test-base)-EPS*bump(radius)[0]) < 1e-10
            outputs[int(radius)] = [round(test-base,10),
                                    round(integral(lambda u:np.sqrt(F(u,4)),base,test),10)]
        clocks[str(ustart)] = outputs
    # k=1/B d/dr. Check the integrated radial-focusing identity with a separate
    # centered difference of B, not the algebraic boundary expression on the right.
    def curvature(u,r):
        delta = 2e-5
        derivative = (B(u,r+delta)-B(u,r-delta))/(2*delta)
        return 2*derivative/(r*B(u,r)**3)
    ratios = []
    for radius in (2.3,2.5,2.85,3.0,3.4,3.7):
        def weighted_curvature(r):
            return np.array([x*curvature(0., x) for x in r])
        actual = integral(weighted_curvature,radius,4)
        expected = 1/B(0.,radius)**2-1
        assert abs(actual-expected) < 3e-8
        ratios.append([radius,round(B(0.,radius),10),round(mass(0.,radius,True)-mass(0.,radius,False),10)])
    signs = [curvature(0.,r) for r in np.linspace(2.05,3.95,120)]
    assert min(signs)<0<max(signs)
    return {
        'dimensionless_length_and_time_unit': 'reference gravitational radius; c=1',
        'epsilon': EPS, 'ell_profile': '1-0.1 tanh(u)',
        'two_receivers_2_and_3_versus_station_4':
            {'columns':['delta_outgoing_retarded_time','delta_proper_time_at_4'], 'launch_time_rows':clocks},
        'all_launches_lower_bound_abs_proper_difference_for_mid_reflector': round(EPS*math.sqrt(1-1.1/4),10),
        'bump_domain_uniform_positive_bound_B': round(.45-.5*EPS*8,8),
        'interior_radius_B_mass_difference_at_u_zero':ratios,
        'signed_outgoing_null_curvature_extrema_sampled_u_zero':np.round([min(signs),max(signs)],8).tolist()
    }


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    data=(json.dumps(calculate(),indent=2)+'\n').encode()
    out=HERE/'independent_results.json'
    if parser.parse_args().check:
        assert data==out.read_bytes()
    else:
        with out.open('xb') as handle:
            handle.write(data)
    print('2350 independent',hashlib.sha256(data).hexdigest()[:12])
