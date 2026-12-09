"""Separate the damping measured at threshold from the unresolved up/down rates."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def no_excitation(beta_up, beta_down, duration):
    """A harmonic birth--death process from vacuum stays geometric."""
    net = beta_up - beta_down
    mean = beta_up*duration if abs(net) < 1e-12 else beta_up*math.expm1(net*duration)/net
    return 1/(1+mean)


def finite_master_check(up, down, t):
    # Project the process to levels 0..29 with a reflecting top.
    n = np.arange(30)
    generator = np.diag(-up*(n+1)-down*n)
    generator[-1, -1] += up*len(n)
    generator += np.diag(up*(n[:-1]+1), -1) + np.diag(down*n[1:], 1)
    # Reversible finite birth/death chains are similar to symmetric matrices.
    s = (up/down)**(n/2)
    eig, vec = np.linalg.eigh(generator*s[None,:]/s[:,None])
    p0 = np.sum(vec[0]**2 * np.exp(eig*t))
    assert abs(p0 - no_excitation(up, down, t)) < 1e-12


def calc(c):
    detuning, w, k = (c[key] for key in ("blue_detuning_hz", "mode_hz", "cavity_halfwidth_hz"))
    create = 1/(k*k+(detuning-w)**2)
    remove = 1/(k*k+(detuning+w)**2)
    asym = create-remove
    r = (create+remove)/asym
    assert math.isclose(r,(k*k+detuning*detuning+w*w)/(2*detuning*w))
    blue_up, blue_down = create/asym, remove/asym
    b = c["bath_occupation_for_design"]
    t = c["short_window_inverse_gain"]
    eta = c["extra_symmetric_jump_over_gain"]
    vacuum_probabilities = []
    for d in (0, eta):
        up = b+blue_up+d
        down = 1+b+blue_down+d
        assert abs(up-down) < 1e-12
        finite_master_check(up, down, t)
        vacuum_probabilities.append(no_excitation(up, down, t))
    separation = abs(vacuum_probabilities[0]-vacuum_probabilities[1])
    return {"sum_over_difference":r,"blue_create_over_gain":blue_up,"blue_remove_over_gain":blue_down,
            "coherent_rates_per_s_for_two_calibrations":
                [[2*math.pi*g*blue_up,2*math.pi*g*blue_down] for g in c["gain_rate_over_two_pi_hz"]],
            "short_window_us_for_two_calibrations":[1e6*t/(2*math.pi*g) for g in c["gain_rate_over_two_pi_hz"]],
            "symmetric_extra_over_gain":eta,"vacuum_return_per_candidate":vacuum_probabilities,
            "vacuum_return_difference":separation,
            "repetitions_sufficient_simple_vs_simple_alpha_005":math.ceil(2*math.log(20)/separation**2),
            "linewidth_only_relative_tolerance_for_subtraction":1/r,
            "cavity_memory_time_us":1e6/(2*math.pi*k)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calc(load("independent_inputs.json"))
    if args.check:
        assert result == load("independent_results.json")
        print("3851 two optical rates, equal-gain added noise and finite-pulse audit verified")
    else:
        print(json.dumps(result, indent=2))
