"""Compare a calibrated moving exchange bond on the same heat-tagged three packets."""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
import json
from math import cos, exp, pi, sin, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
EYE = np.eye(6)
TWO = np.eye(2)
N = np.diag([0., 1.])
RAISE = np.array([[0., 0.], [1., 0.]])
WORDS = list(permutations(range(3)))
ORDERED = EYE[:, 0]


def read(name):
    return json.loads((HERE/name).read_bytes())


def evolve(h, t):
    values, vectors = np.linalg.eigh(h)
    return (vectors * np.exp(-1j*t*values)) @ vectors.conj().T


def swap(i, j):
    columns = []
    for word in WORDS:
        out = list(word)
        out[i], out[j] = out[j], out[i]
        columns.append(WORDS.index(tuple(out)))
    return EYE[:, columns]


S12, S23, S31 = [swap(i, j) for i,j in [(0,1), (1,2), (2,0)]]


def energy_projection(h, energy):
    eigenvalues, vectors = np.linalg.eigh(h)
    subspace = vectors[:, np.isclose(eigenvalues, energy)]
    assert subspace.shape[1] == 2
    return subspace @ subspace.T


def number(x):
    value = round(float(x), 10)
    return value if value != 0 else 0.


def squared(v):
    return float(np.vdot(v, v).real)


def expected(v, op):
    return float(np.vdot(v, op @ v).real)


def coin_gate(h, r, lo, hi, g, bare):
    h0 = np.kron(h, TWO) + np.kron(EYE, 2*r*N)
    exchange = S12 if bare else lo @ S12 @ hi
    lower = np.kron(exchange, RAISE)
    unitary = evolve(h0 + g*(lower + lower.T), pi/g)
    return unitary.reshape(6, 2, 6, 2).transpose(1, 3, 0, 2)


def analytic_meter(r, m, shift, dwell, sign):
    # In each standard doublet H=rZ and S23=mZ+sqrt(1-m^2)X.
    u, v = [sqrt(r*r + shift*shift + 2*r*d*m)
            for d in [-shift, shift]]
    cu, cv = cos(u*dwell), cos(v*dwell)
    su, sv = sin(u*dwell), sin(v*dwell)
    real = cu*cv + su*sv*(r*r-shift*shift)/(u*v)
    imag = sign*(su*cv*(r-shift*m)/u - cu*sv*(r+shift*m)/v)
    flip = (1-m*m)*shift*shift*((su/u)**2 + (sv/v)**2)/2
    return complex(real, imag), flip


def experiment(h, r, m, params, source_high, g, bare):
    lo, hi = energy_projection(h, -r), energy_projection(h, r)
    usable = lo @ S12 @ hi
    np.testing.assert_allclose(usable.T @ usable, hi/4, atol=2e-14)
    shift = params["two_well_exchange_offset_J0"]
    dwell = params["meter_time_times_r_over_hbar"]/r
    left, right = [evolve(h + k*shift*S23, dwell) for k in [-1, 1]]
    coin = coin_gate(h, r, lo, hi, g, bare)
    p_heat = np.zeros(3)  # indices -1, 0, +1 -> 0, 1, 2
    net_meter_work = 0.
    full_signed_y = 0.
    first_switch_work = 0.
    joint = {}
    for old in range(2):
        weight = [1-source_high, source_high][old]
        for new in range(2):
            event = coin[new,old] @ ORDERED
            prob = squared(event)
            shift_index = new-old
            p_heat[shift_index+1] += weight*prob
            first_switch_work += weight*(expected(event,h)+2*r*shift_index*prob)
            arm_l, arm_r = left @ event, right @ event
            contrast = np.vdot(arm_l, arm_r)/prob
            meter_work = ((expected(arm_l,h)+expected(arm_r,h))/2-expected(event,h))/prob
            net_meter_work += weight*prob*meter_work
            full_signed_y += weight*prob*shift_index*contrast.imag
            mark = {}
            for y in (-1, 1):
                state = (arm_l - 1j*y*arm_r)/2
                mark[str(y)] = [number(weight*squared(coin[k,0] @ state)) for k in range(2)]
            assert abs(sum(sum(pair) for pair in mark.values()) - weight*prob) < 4e-10
            data = {"ready_probability": number(weight*prob),
                    "meter_X_Y_given_coins": [number(contrast.real),number(contrast.imag)],
                    "packet_energy_change_in_meter_given_coins_J0": number(meter_work),
                    "ready_joint_by_meter_Y_then_fresh_coin_low_high": mark}
            if shift_index:
                sign = -shift_index
                fav, other = (hi,lo) if sign == 1 else (lo,hi)
                contamination = 1-expected(event,fav)/prob
                flip = (expected(arm_l,other)+expected(arm_r,other))/(2*prob)
                data["wrong_or_outside_target_shell_before_meter"] = number(contamination)
                data["opposite_shell_after_meter"] = number(flip)
                if not bare:
                    predicted, expected_flip = analytic_meter(r,m,shift,dwell,sign)
                    np.testing.assert_allclose([contrast.real,contrast.imag,flip,contamination],
                                               [predicted.real,predicted.imag,expected_flip,0.],atol=3e-12)
                    np.testing.assert_allclose(meter_work,-2*sign*r*flip,atol=3e-12)
            joint[f"{old}_to_{new}"] = data
    np.testing.assert_allclose(sum(p_heat), 1, atol=5e-13)
    if not bare:
        np.testing.assert_allclose(p_heat,[source_high/3,2/3,(1-source_high)/3],atol=2e-12)
        np.testing.assert_allclose(first_switch_work, 0.,atol=2e-12)
    return {"heat_decrease_zero_increase": list(map(number,p_heat)),
            "first_coin_mean_gain_J0":number(2*r*(p_heat[2]-p_heat[0])),
            "first_switch_mean_work_on_packet_and_coin_J0":number(first_switch_work),
            "meter_stage_mean_work_on_packet_J0":number(net_meter_work),
            "signed_heat_steps_times_meter_Y_all_ready":number(full_signed_y),
            "first_coin_and_later_records":joint}


def main():
    p = read("inputs.json")
    source = read(p["calibrated_pair_exchange"])
    old = read(p["previous_coin_readout"])
    inventory = read(p["ordered_source"])
    ready = Fraction(inventory["ordered_and_parent_ready"])
    assert p["geometries"]["A"] == source["exchange_J12_J23_J31"]
    ans = {"round":2292, "source_ready_per_original_root":str(ready)}
    previous = None
    for label, (a,b,c) in p["geometries"].items():
        r = sqrt(a*a+b*b+c*c-a*b-b*c-c*a)
        h = a*S12+b*S23+c*S31
        m = (2*b-a-c)/(2*r)
        high = 1/(1+exp(source["beta_J0"]*2*r))
        ideal = experiment(h,r,m,p,high,p["bare_coin_coupling_J0"],False)
        bare = experiment(h,r,m,p,high,p["bare_coin_coupling_J0"],True)
        np.testing.assert_allclose(ideal["first_coin_mean_gain_J0"],
                                   old["ordered_source_after_one_neutral_coin"]["coin_energy_gain"],atol=2e-9)
        ans[label] = {"matrix_element_of_S23_in_upper_octet":number(m),
                      "upper_minus_lower_force_over_kappa":number(-2*m),
                      "ideal_frequency_selected_coin":ideal, "unfiltered_rectangular_coin":bare,
                      "unfiltered_signed_Y_per_original_root":number(float(ready)*bare["signed_heat_steps_times_meter_Y_all_ready"])}
        if previous is not None:
            h_a,bare_a=previous
            np.testing.assert_allclose(S12 @ h_a @ S12,h)
            np.testing.assert_allclose(bare["heat_decrease_zero_increase"],
                                       bare_a["heat_decrease_zero_increase"],atol=2e-10)
        previous=h,bare
    return ans


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    encoded=(json.dumps(main(),indent=2)+"\n").encode("utf-8")
    output=HERE/"results.json"
    if opts.check:
        if output.read_bytes()!=encoded:
            raise SystemExit("Recorded joint force/heat results differ.")
    else:
        output.write_bytes(encoded)
    print("2292",sha256(encoded).hexdigest()[:12])
