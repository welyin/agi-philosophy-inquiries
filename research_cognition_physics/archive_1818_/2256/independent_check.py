"""One transaction, two independent spherical acceleration probes."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def unit(v):
    return tuple(x / math.sqrt(dot(v, v)) for x in v)


def inventories():
    radial, side = unit((1, 1, 1)), unit((1, -1, 0))
    packets = []
    for r, change in ((3, -1), (1.5, 1)):
        for amount, sign, offset in ((7, 1, 0), (5, -1, .02), (2, -1, -.05)):
            place = tuple(sign*r*x + offset*y for x, y in zip(radial, side))
            packets.append((change*amount, place))
    assert all(dot(place, place) > 1 for _, place in packets)
    assert sum(m for m, _ in packets) == 0
    assert all(abs(sum(m*x[i] for m, x in packets)) < 1e-13 for i in range(3))
    return packets


def reading(direction, packets):
    return sum(m*(1-dot(direction,x)) /
               (1+dot(x,x)-2*dot(direction,x))**1.5 for m, x in packets)


def sphere_rules():
    axes = [tuple(sign if j == i else 0 for j in range(3))
            for i in range(3) for sign in (-1,1)]
    corners = [unit(v) for v in itertools.product((-1,1), repeat=3)]
    return axes, corners


def legendre_sequence(x, order):
    values = [1, x]
    for n in range(2, order+1):
        values.append(((2*n-1)*x*values[-1]-(n-1)*values[-2])/n)
    return values


def continuum_square(packets, order):
    # Direction integral via the addition theorem for ordinary Legendre polynomials.
    terms = []
    for a, x in packets:
        for b, y in packets:
            inverse_radius_product = 1 / math.sqrt(dot(x,x)*dot(y,y))
            cosine = max(-1, min(1, dot(x,y)*inverse_radius_product))
            poly = legendre_sequence(cosine, order)
            terms.extend(a*b * n*n/(2*n+1) * inverse_radius_product**(n+1) * poly[n]
                         for n in range(1, order+1))
    return math.fsum(terms)


def angular_integral(packets, order=48):
    # Independent direct integration in cos(theta) and phi.
    mean = square = 0
    nphi = 2*order
    for i in range(1, order+1):
        z = math.cos(math.pi*(i-.25)/(order+.5))
        for _ in range(7):
            p = legendre_sequence(z, order)
            derivative = order*(p[-2]-z*p[-1])/(1-z*z)
            z -= p[-1] / derivative
        p = legendre_sequence(z, order)
        derivative = order*(p[-2]-z*p[-1])/(1-z*z)
        weight = 1 / ((1-z*z)*derivative**2*nphi)
        radius = math.sqrt(1-z*z)
        for index in range(nphi):
            phi = 2*math.pi*index/nphi
            v = reading((radius*math.cos(phi),radius*math.sin(phi),z),packets)
            mean += weight*v
            square += weight*v*v
    return mean, square


def tail_limits(l, ratio):
    s = ratio*ratio
    inside = ratio**l*((l+1)-(l-1)*s)/(1-s)**2
    outside = ratio**(l+1)*(l-(l-2)*s)/(1-s)**2
    return inside, outside


def show(x):
    return round(float(x), 10) + 0.0


def run():
    config = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8-sig"))
    acceleration_unit = (config["Newton_G_m3_kg_s2"]*config["Planck_J_s"]
                         *config["illustrative_frequency_Hz"] /
                         (config["c_m_s"]**2*config["illustrative_radius_m"]**2))
    packets = inventories()
    a, b = sphere_rules()
    r6 = [reading(v,packets) for v in a]
    r8 = [reading(v,packets) for v in b]
    assert min(r6) > 0 and sum(r8) < 0
    checkdir = [(v, F(1,15)) for v in a] + [(v, F(3,40)) for v in b]
    for powers in itertools.product(range(6),repeat=3):
        if sum(powers) > 5:
            continue
        integral = 0
        if all(p % 2 == 0 for p in powers):
            factors = [math.prod(range(1,p,2)) for p in powers]
            integral = math.prod(factors)/math.prod(range(1,sum(powers)+2,2))
        actual = sum(w*math.prod(x**p for x,p in zip(v,powers)) for v,w in checkdir)
        assert abs(actual-integral) < 1e-14
    mean, square = angular_integral(packets)
    series = continuum_square(packets, 64)
    assert abs(mean) < 1e-10 and abs(square-series) < 1e-8
    q = F(4,9)
    tail = F(28**2,2)*q**66*(65-64*q)/(1-q)**2
    bounds = {}
    for l, label in ((4,"six_axes"),(6,"six_axes_plus_eight_corners")):
        eps_in, eps_out = tail_limits(l,F(1,4))
        bounds[label] = {"error_per_inside_mass":show(eps_in),
                         "error_per_outside_mass":show(eps_out),
                         "worst_28_mass_budget":show(28*max(eps_in,eps_out))}
    u = unit((1,2,3))
    tiny = [(1, tuple(.999*x for x in u)), (-1,tuple(1.001*x for x in u))]
    max_probe = max(abs(reading(v,tiny)) for v in a+b)
    prob = F(1, 2*129*50**2)
    return {"mass_unit":"one energy increment divided by c squared; radius unit R",
            "one_unit_acceleration_in_main_illustrative_SI_scale":acceleration_unit,
            "outside_balanced_transfer":{
                "true_enclosed_change":0,"net_source_mass":0,"net_dipole":[0,0,0],
                "six_axis_readings":list(map(show,r6)), "eight_corner_mean":show(sum(r8)/8),
                "six_axis_mean":show(sum(r6)/6),
                "fourteen_point_mean":show(sum(r6)/15+3*sum(r8)/40),
                "one_uniform_direction_second_moment":show(series),
                "two_independent_uniform_directions_product_mean":0,
                "series_truncation_upper_bound":float(tail)},
            "guard_band_inside_R_over4_or_outside_4R":bounds,
            "near_surface_crossing_of_one_unit":{
                "enclosed_change":1,"largest_of_14_absolute_readings":show(max_probe)},
            "fixed_prepared_pattern_match_two_prespecified_triples_same_fixed_wire":{
                "blind_probability_each_as_fraction":str(prob),
                "blind_double_probability":float(prob**2), "targeted_double_probability":.25}}


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--check",action="store_true")
    payload = (json.dumps(run(),indent=2)+"\n").encode()
    out = Path(__file__).with_name("independent_results.json")
    if arg.parse_args().check:
        if json.loads(out.read_bytes()) != json.loads(payload):
            raise SystemExit("2256 independent replay mismatch")
    else:
        out.write_bytes(payload)
    print("2256 finite surface probes",hashlib.sha256(payload).hexdigest()[:12])
