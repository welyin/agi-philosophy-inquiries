"""A single flying wavepacket crossing a row of thermal four-register contacts."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from inventory import inventory_report
from train_bound import train_report

HERE = Path(__file__).resolve().parent


def write_report(result, check):
    path = HERE/"results.json"
    data = json.dumps(result, indent=2, ensure_ascii=False)+"\n"
    if check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
        print("2524 main", hashlib.sha256(data.encode()).hexdigest()[:12])
    else:
        path.write_bytes(data.encode())


def thermal_prob(word, denominators):
    p = Fraction(1)
    for n, d in zip(word, denominators, strict=True):
        p *= Fraction(d**(2-n), d**2+d+1)
    return p


def propagation(k, potential, length):
    q = np.sqrt(k*k-potential)
    c, s = np.cos(q*length), np.sin(q*length)
    return np.array([[c, (k/q)*s],[-(q/k)*s,c]]).transpose(2,0,1)


def outputs(matrix):
    a, b = matrix[:,0,0], matrix[:,0,1]
    c, d = matrix[:,1,0], matrix[:,1,1]
    divisor = a+d+1j*(c-b)
    t, r = 2/divisor, (d-a-1j*(b+c))/divisor
    assert np.max(np.abs(np.abs(t)**2+np.abs(r)**2-1)) < 1e-11
    return np.array([t,r]).T


def overlap(first, second):
    # Compound trapezoid weights for a uniform packet in wave number.
    integrand = np.sum(first.conj()*second, axis=1)
    return (integrand[1:].sum()+integrand[:-1].sum())/(2*(len(integrand)-1))


def two_station(n, gap, count, ratios, bias):
    k0 = math.pi*math.sqrt((n*n+(n+1)**2)/2)
    g = math.pi**2*(2*n+1)/2
    k = k0*np.linspace(*ratios,count)
    single = {j: propagation(k,j*g,1) for j in (-1,0,1)}
    free = propagation(k,0,gap)
    states = {bits:outputs(single[bits[1]] @ free @ single[bits[0]])
              for bits in itertools.product((-1,0,1), repeat=2)}
    bare = overlap(outputs(single[-1]), outputs(single[1]))
    for pivot in (0,1):
        left, right = [0,0], [0,0]
        left[pivot], right[pivot] = -1, 1
        assert abs(overlap(states[tuple(left)],states[tuple(right)])-bare) < 2e-12
    pair = sum(overlap(states[(-u,-v)],states[(u,v)]).real
               for u,v in itertools.product((-1,1), repeat=2))/4
    return {"one_flight_two_active_ZZ":sig(bias**2*pair),
            "independent_flights_two_active_ZZ":sig((bias*bare.real)**2),
            "conditional_difference":sig(bias**2*(pair-bare.real**2))}


def sig(number):
    return float(f"{number:.8g}")


def run():
    inputs = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    old = json.loads((HERE/inputs["source"]).read_text(encoding="utf-8"))
    previous = json.loads((HERE/inputs["bounds"]).read_text(encoding="utf-8"))
    scattering = previous["same_finite_mass_controller"]
    denominators = old["fugacity_denominators"][-1]
    pi, pf = (thermal_prob(old[name], denominators) for name in ("initial","flipped"))
    a = float(pi+pf)
    contrast = float(pi-pf)/(2*math.sqrt(float(pi*pf)))
    assert (pi-pf)**2 == 4*pi*pf*Fraction(255,32)**2
    # Round the inherited certified bound DOWN.
    eta = math.floor(scattering["analytic_lower_abs_imag_overlap"]*10**8)/10**8
    def margin(size):
        return contrast*((1+eta)*math.exp((size-1)*math.log1p(-a))-1)
    limit = 1
    while margin(limit+1)>7:
        limit += 1
    def stats(size):
        pnone = math.exp(size*math.log1p(-a))
        psingle = size*a*math.exp((size-1)*math.log1p(-a))
        return {"stations":size, "lower_R":sig(margin(size)),
                "expected_active":sig(size*a), "probability_any_active":sig(1-pnone),
                "joint_material_half_trace_bound":sig(max(0,1-pnone-psingle))}
    bias = float((pi-pf)/(pi+pf))
    cases = [two_station(scattering["n"], distance, inputs["uniform_packet_quadrature"],
                         inputs["frequency_ratios"], bias) for distance in inputs["gaps_in_slab_widths"]]
    refined = two_station(scattering["n"],0.25,2*inputs["uniform_packet_quadrature"]-1,
                          inputs["frequency_ratios"],bias)
    assert abs(refined["conditional_difference"] - cases[1]["conditional_difference"]) < 1e-10
    assert max(abs(case["conditional_difference"]) for case in cases) > 1e-8
    stock = inventory_report(old["initial"],old["flipped"],denominators,pi,pf,eta)
    sharp = train_report(scattering["n"],inputs["frequency_ratios"],pi,pf,
                         stock["any_other_given_i"],stock["inventory_per_rail"])
    return {"active_fraction":str(pi+pf),"active_probability":sig(a),
            "single_signed_overlap_lower":eta,"largest_size_certified_by_bound":limit,
            "rows":[stats(x) for x in (1,10,100,limit,limit+1,1057)],
            "joint_two_active_probability":sig(a*a),"two_station_gap_tests":cases,
            "refined_quarter_gap_test":refined,
            "fixed_type_ancestor":stock,"multiple_reflection_bound":sharp}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    write_report(run(), parser.parse_args().check)
