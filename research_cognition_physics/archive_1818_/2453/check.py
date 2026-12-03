"""Equatorial Kerr ray receipts, nonzero angular acceptance, and first-order area."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def put(x):
    return round(float(x), 9) + 0.


def delta(r, a):
    return r*r - 2*r + a*a


def reduced_radial(r, a, b, q):
    return r**3 + (a*a-b*b)*r + 2*(b-a)**2 - q*delta(r, a)/r


def source(r, a):
    area_factor = (r*r + a*a)**2 - a*a*delta(r, a)
    lapse = math.sqrt(r*r*delta(r, a)/area_factor)
    return lapse, 2*a*r/area_factor, math.sqrt(area_factor)/r


def turning_root(a, b, q, lo, hi):
    assert reduced_radial(lo, a, b, q) < 0 < reduced_radial(hi, a, b, q)
    for _ in range(64):
        mid = (lo+hi)/2
        if reduced_radial(mid, a, b, q) > 0:
            hi = mid
        else:
            lo = mid
    return (lo+hi)/2


def return_equator(a, b, radius, turning, order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    y = (nodes+1)/2
    r = turning + (radius-turning)*y*y
    # Cancel the simple turning-point square root before integrating.
    tail = r*r + r*turning + turning*turning + a*a-b*b
    measure = 2*math.sqrt(radius-turning) * weights / np.sqrt(r*tail)
    p = r*r + a*a - a*b
    dt = measure @ (a*(b-a) + (r*r+a*a)*p/delta(r, a))
    phi = measure @ (b-a + a*p/delta(r, a))
    return dt, phi


def stationary_area(m, j):
    return 8*math.pi*(m*m + math.sqrt(m**4-j*j))


def compute():
    inp = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    old = json.loads((HERE/inp["old_orbital_source"]).read_text(encoding="utf8"))
    assert abs(old["abs_Lz_c_over_total_energy_R"] - 1/math.sqrt(5)) < 1e-9
    a = inp["spin_a_over_M"]
    radius = inp["emission_Boyer_Lindquist_radius_over_M"]
    width = inp["impact_half_width_over_M"]
    qmax = inp["carter_q_max_over_M2"]
    lo, hi = inp["return_root_bracket_over_M"]
    horizon = 1+math.sqrt(1-a*a)
    omega = a/(2*horizon)
    kappa = (horizon-1)/(2*horizon)
    lapse, omega_src, circumference_radius = source(radius, a)
    critical = []
    for sign in (1, -1):
        rph = 2*(1+math.cos(2/3*math.acos(-sign*a)))
        bc = a+sign*rph**1.5
        assert abs(reduced_radial(rph, a, bc, 0)) < 1e-10
        assert abs(3*rph*rph+a*a-bc*bc) < 1e-10
        critical.append(put(bc))
    rows = []
    for b in inp["impact_centers_over_M"]:
        local = (1-b*omega_src)/lapse
        sine = b/(local*circumference_radius)
        assert np.isclose(local*(lapse + omega_src*circumference_radius*sine), 1)
        assert np.isclose(local*circumference_radius*sine, b)
        captured = critical[1] < b < critical[0]
        area = (1-omega*b) if captured else 0
        if captured:
            near = min(abs(b-width-a), abs(b+width-a))
            far = max(abs(b-width), abs(b+width))
            margin = 3*near**(4/3) + a*a-far*far
            assert margin > qmax
            # A separate derivative of the stationary endpoint area.
            eps = 1e-5
            deriv = (stationary_area(1+eps,a+b*eps)-stationary_area(1-eps,a-b*eps))/(2*eps)
            assert abs(kappa*deriv/(8*math.pi)-area) < 1e-7
        else:
            margin = None
        rows.append({"b_over_M":b, "local_energy_over_Killing_energy":put(local),
                     "azimuthal_fraction_of_local_momentum":put(sine),
                     "captured_center":captured, "incident_generator_energy_over_E":put(1-omega*b),
                     "area_kappa_over_8pi_per_emitted_E_first_order":put(area),
                     "uniform_equatorial_R_over_Delta_lower_bound_M2":put(margin) if captured else None})
    b = 5.
    bm, bp = b-width, b+width
    assert reduced_radial(lo,a,bm,0) < 0 and reduced_radial(hi,a,bp,qmax) > 0
    assert 3*lo*lo+a*a-bp*bp-qmax > 0
    turning = turning_root(a,b,0,lo,hi)
    dt, angle = return_equator(a,b,radius,turning,64)
    refined = return_equator(a,b,radius,turning,96)
    assert np.max(np.abs(np.array(refined)-[dt,angle])) < 1e-10
    h = min(1.,3-(bp*bp+qmax-a*a)/(lo*lo))
    ctime = a*bp/(lo*lo) + (1+a*a/(lo*lo))*(1+2*lo/delta(lo,a))
    tbound = 4*math.sqrt(radius-lo)*math.sqrt((radius+2*hi)/3)*ctime/math.sqrt(h)
    lat = math.asin(math.sqrt(qmax/(bm*bm-a*a)))
    assert 0 < h and dt < tbound < 135 and lat < .093
    mixtures = []
    for same in (True,False):
        outcomes = [(-1,-1),(1,1)] if same else list(itertools.product((-1,1),repeat=2))
        ret = np.array([sum(v>0 for v in pair) for pair in outcomes])
        normalized_area = (2-ret)*(1+5*omega)/2
        mixtures.append({"wiring":"common" if same else "independent",
                         "probabilities_0_1_2_returns": [put(np.mean(ret==i)) for i in range(3)],
                         "mean_and_variance_of_normalized_area":[put(np.mean(normalized_area)),
                                                                put(np.var(normalized_area))]})
    assert mixtures[0]["mean_and_variance_of_normalized_area"][0] == mixtures[1]["mean_and_variance_of_normalized_area"][0]
    return {"round":2453, "r_plus_over_M":put(horizon), "Omega_H_times_M":put(omega),
            "kappa_times_M":put(kappa), "critical_b_prograde_retrograde":critical,
            "source_lapse_drag_M_and_circumference_radius_over_M":[put(v) for v in (lapse,omega_src,circumference_radius)],
            "center_rays":rows,
            "positive5_return":{"turning_radius_M":put(turning), "BL_time_M":put(dt),
                                "equatorial_belt_proper_time_M":put(lapse*dt),
                                "coordinate_azimuth_radians":put(angle),"relative_to_emitting_ZAMO_radians":put(angle-omega_src*dt)},
            "finite_b_and_q_window":{"upper_BL_time_M":put(tbound), "max_abs_latitude_radians":put(lat),
                                    "minimum_tail_factor_h":put(h)},
            "opposite3_area_difference_over_sum":put(3*omega),
            "equal_total_E_zero_total_J_absorbed":{"plus_minus3_normalized_area":1,
                                                  "plus_minus5_normalized_area":put((1+5*omega)/2)},
            "two_individually_tagged_equal_pulses":mixtures}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = HERE/"results.json"
    data = (json.dumps(compute(),ensure_ascii=False,indent=2)+"\n").encode("utf8")
    if args.check or target.exists():
        assert target.read_bytes() == data
    else:
        target.write_bytes(data)
    print("2453 main",hashlib.sha256(data).hexdigest()[:12])
