"""Independent double-null corner, finite-energy witness and two-point calibration."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def coordinate(mass):
    return mass + mass**3/10


def derivative(mass):
    return 1 + 3*mass**2/10


def mass_from(target):
    low, high = -10., 10.
    for _ in range(75):
        mid = (low+high)/2
        if coordinate(mid) < target:
            low = mid
        else:
            high = mid
    return (low+high)/2


def composition(a, b, c):
    return mass_from(coordinate(b)+coordinate(c)-coordinate(a))


def integrate_inverse_speed(a, m):
    nodes, weights = np.polynomial.legendre.leggauss(16)
    points = (a+m)/2 + (m-a)*nodes/2
    speeds = np.array([(composition(a, x, a+1e-5)-composition(a, x, a-1e-5))/2e-5
                       for x in points])
    return (m-a)*float(weights @ (1/speeds))/2


def run():
    # Four sectors of an actual continuous, piecewise smooth spherical metric.
    # At crossing C=4, k_minus=du and k_plus=dv in vector notation.
    r0 = 6.
    u_slopes = np.array([-.77, -.92])
    v_slopes = np.array([.9, 1.08])
    metric_parts = []
    for power in [1., 1.7]:
        ru, rv = -(-u_slopes)**power, v_slopes**power
        theta_minus = 2*ru/r0
        theta_plus = 2*rv/r0
        chi = -r0*r0*np.outer(theta_minus, theta_plus)/4
        assert abs(np.linalg.det(chi)) < 1e-14
        metric_parts.append(chi)
    assert np.allclose(metric_parts[1], metric_parts[0]**1.7)

    a, calibration, test = .15, .82, .51
    def clock(mass):
        return .79*np.exp(-.38*coordinate(mass))
    f_a, f_c = np.log(clock(a)), np.log(clock(calibration))
    inverse_integral = integrate_inverse_speed(a, test)
    norm = integrate_inverse_speed(a, calibration)
    inferred = np.exp(f_a + (f_c-f_a)*inverse_integral/norm)
    assert abs(inferred-clock(test)) < 1e-9
    b, c = .88, .55
    d = composition(a, b, c)
    fake = d+.4*(b-a)**2*(c-a)**2
    def residual(x):
        return np.log(clock(x))+np.log(clock(a))-np.log(clock(b))-np.log(clock(c))
    plausible = residual(d)
    falsified = residual(fake)
    assert abs(plausible) < 1e-13 < 1e-3 < abs(falsified)
    alt_test = clock(test)**1.7
    assert abs(alt_test-clock(test)) > .04

    # Changing a finite-radius shell while leaving the external metric literally identical.
    def bump(radius):
        x = (radius - 6.)/1.5
        return np.exp(-x*x/(1-x*x)) if abs(x) < 1 else 0.
    def redshift_factor(radius, mass, other):
        f = 1-2*mass/radius
        p = 1+.7*bump(radius) if other else 1.
        return f**p
    far_mass = .57
    outer = 30.
    far_chi = [redshift_factor(outer, far_mass, other) for other in [False, True]]
    assert far_chi[0] == far_chi[1]
    finite_chi = [redshift_factor(6., far_mass, other) for other in [False, True]]
    assert abs(finite_chi[0]-finite_chi[1]) > .05
    return {"round": 2766,
            "independent_corner_matrix": metric_parts[0].round(9).tolist(),
            "powered_corner_matrix": metric_parts[1].round(9).tolist(),
            "clock_at_heldout_mass": round(float(inferred), 9),
            "clock_residual_valid_held_pair": round(float(abs(plausible)), 9),
            "clock_residual_same_infinitesimal_but_wrong_finite_composition": round(float(falsified), 9),
            "mass_only_heldout_clock_candidates": [round(float(clock(test)), 9), round(float(alt_test), 9)],
            "finite_radius_metrics": [round(float(x), 9) for x in finite_chi],
            "common_exterior_factor": round(float(far_chi[0]), 9)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    blob = (json.dumps(run(), indent=2) + "\n").encode("utf8")
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert path.read_bytes() == blob
    else:
        path.write_bytes(blob)
    print("2766 independent", hashlib.sha256(blob).hexdigest()[:12])
