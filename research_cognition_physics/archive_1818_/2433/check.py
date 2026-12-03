"""Paid chiral exchange states, finite square vacuum clocks, and a masked extra circulation."""
import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent


def exchange_bond_currents(n, J, sign):
    bonds = []
    for i in range(n):
        j = (i + 1) % n
        bond = np.zeros((n,n))
        bond[i,i] = bond[j,j] = 0.5
        bond[i,j] = bond[j,i] = -J
        bonds.append(bond)
    H = sum(bonds)
    state = np.exp(1j*sign*(math.pi/2)*np.arange(n))/math.sqrt(n)
    assert np.allclose(H@state, state)
    for i, left in enumerate(bonds):
        right = bonds[(i+1) % n]
        prev = bonds[(i-1) % n]
        energy_current = 1j*(left@right-right@left)
        previous_current = 1j*(prev@left-left@prev)
        assert np.allclose(1j*(H@left-left@H), previous_current-energy_current)
        assert abs(state.conj()@energy_current@state-sign*2*J/n)<1e-13
        assert abs(state.conj()@left@state-1/n)<1e-13
    return sign*2*J/n


def mutual(a,b,z):
    def pair(s):
        def primitive(w):
            return w*math.asinh(w/s) - math.hypot(w,s)
        return 2*(primitive(a+b)-primitive(a-b))
    return 4*(pair(math.hypot(z,a-b))-pair(math.hypot(z,a+b)))


def mutual_interval(a,b,z,n):
    # Integrate straight parallel segments. Every midpoint reciprocal root has
    # a rigorously rounded rational interval; the truncation error is bounded
    # separately by the second derivative on both affine pieces of the weight.
    scale = 10**10
    def strip(s2):
        total, uncertainty = F(), F()
        for lower, upper, slope in ((F(), abs(a-b), 0), (abs(a-b), a+b, -1)):
            if lower == upper:
                continue
            step = (upper-lower)/n
            for j in range(n):
                u = lower+(2*j+1)*step/2
                weight = 2*min(a,b) if slope == 0 else a+b-u
                r = s2 + u*u
                k = math.isqrt(scale**2 * r.denominator // r.numerator)
                total += 2*step*weight*F(2*k+1,2*scale)
                uncertainty += step*weight/scale
            bound2 = 4*min(a,b)/z**3 + 2*abs(slope)/z**2
            uncertainty += 2*(upper-lower)**3*bound2/(24*n*n)
        return total, uncertainty
    close,err_close = strip(z*z+(a-b)**2)
    far,err_far = strip(z*z+(a+b)**2)
    mid,err = 4*(close-far),4*(err_close+err_far)
    return mid-err,mid+err


def cross(x,y):
    return [x[(i+1)%3]*y[(i+2)%3]-x[(i+2)%3]*y[(i+1)%3] for i in range(3)]


def dot(x,y):
    return sum(a*b for a,b in zip(x,y))


def run():
    inputs = json.loads((D/"inputs.json").read_text(encoding="utf-8"))
    old = json.loads((D/inputs["source_ledger"]).read_text(encoding="utf-8"))
    cohort = old["cohorts"]["-1"]
    sub = next(row for row in old["subshells"] if row["r"]==0)
    lanes = inputs["lane_sizes"]
    assert sum(lanes)==16 and sub["weights_at_0_2_3"][0]==math.comb(16,3)
    accepted = math.prod(lanes)
    probability = F(cohort["eligible"],old["all_source_starts"])*F(accepted,sub["shell_size"])
    J = F(inputs["exchange_J_in_gap_units"])
    currents = [exchange_bond_currents(n,float(J),s) for n,s in zip(lanes,inputs["orientation_control"])]
    for n,s in zip(lanes,inputs["orientation_control"]):
        exchange_bond_currents(n,float(J),-s)
    inner = currents[0]+currents[1]
    assert currents[-1]/inner == -0.25
    b = F(inputs["clock_half_side_in_a"])
    z = list(map(F,inputs["clock_heights_in_a"]))
    radii = list(map(F,inputs["hidden_current_half_sides_in_a"]))
    n = inputs["rational_midpoint_subintervals"]
    loop_table = {}
    def certified(a,h):
        key = (a,h)
        if key not in loop_table:
            bounds = mutual_interval(a,b,h,n)
            value = mutual(float(a),float(b),float(h))
            assert float(bounds[0]) < value < float(bounds[1])
            loop_table[key] = value,bounds
        return loop_table[key]
    kernels = [certified(F(1),h)[0]-certified(F(2),h)[0]/4 for h in z]
    moments = [a*a for a in radii]
    cal = [certified(a,z[0]) for a in radii]
    test = [certified(a,z[-1]) for a in radii]
    coefficients = cross(moments,[v for v,_ in cal])
    residual = dot(coefficients,[v for v,_ in test])
    intervals = [interval for _,interval in cal+test]
    determinants = [dot(cross(moments,choices[:3]),choices[3:]) for choices in itertools.product(*intervals)]
    assert min(determinants)>1 and max(determinants)<2
    assert abs(float(dot(moments,coefficients)))<1e-12
    assert abs(dot([v for v,_ in cal],coefficients))<1e-12
    hplanck = 6.62607015e-34
    c,grav = 299792458,6.67430e-11
    example = inputs["illustrative_only"]
    length = example["half_side_metres"]
    gap = hplanck*example["gap_frequency_hertz"]
    power = float(J)*gap*gap/(hplanck/(2*math.pi))
    return {
        "source": {"eligible_negative":cohort["eligible"],"old_start":old["all_source_starts"],
                   "equal_subshell":sub["shell_size"],"one_per_lane_address_words":accepted,
                   "start_probability":str(probability),"conditional_on_negative":str(F(accepted,sub["shell_size"]))},
        "currents_in_gap_squared_over_hbar":currents,
        "finite_clock": {"units":"-8G P a/c^6, signed orientation half-difference",
                         "height_over_a":[str(h) for h in z],
                         "dimensionless_delays":[round(v,12) for v in kernels],
                         "ratios_to_first":[round(v/kernels[0],12) for v in kernels]},
        "hidden_return": {"radii_over_a":list(map(str,radii)),
                          "signed_power_coefficients_in_arbitrary_small_common_unit":[round(float(q),10) for q in coefficients],
                          "zero_angular_momentum_and_first_clock":True,"third_clock_shift":round(float(residual),12),
                          "certified_signed_determinant_in_open_interval":[1,2]},
        "illustrative_SI": {"inner_power_watts":float(f"{power:.9e}"),
                            "first_reversal_half_difference_seconds":float(f"{-8*grav*power*length*kernels[0]/c**6:.9e}"),
                            "effective_group_velocity_over_c":round(4*length*float(J)*gap/(hplanck/(2*math.pi))/c,10)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    target = D/"results.json"
    data = (json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode("utf-8")
    if args.check:
        if target.read_bytes()!=data:
            raise SystemExit("2433 results differ")
    else:
        with target.open("xb") as out:
            out.write(data)
    print("2433 primary",hashlib.sha256(data).hexdigest()[:12])
