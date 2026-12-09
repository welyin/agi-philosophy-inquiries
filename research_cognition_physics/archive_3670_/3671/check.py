"""Predict the registered partner/shape readout and mechanical energy from held-out loading."""
import argparse
import json
from math import cos, isclose, pi, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def shape_constants(mass, low, high, ratio):
    k = mass * low**2 / 2
    h = mass * (high**2 - low**2) / 2
    chi = 0.25 * (1 / k + 1 / (k + h))
    stiffness = 1 / (ratio * chi)
    return k, h, stiffness - h / 2, 4 * stiffness / mass


def response(freq2, t):
    return (1 - cos(sqrt(freq2) * t)) / freq2


def rhombus(mass, side, k, h, extra, force, stop):
    """Track lengths and velocities before a release at stop with the exact central forces."""
    rest = sqrt(2) * side

    def rates(y):
        a, b, va, vb = y
        plus, minus = rest + a, rest + b
        edge = np.hypot(plus, minus) / 2
        edge_factor = k * (edge - side) / edge
        recoil = extra * (a - b)
        return np.array([va, vb, 2 * (force - h*a - recoil - edge_factor*plus) / mass,
                         2 * (-h*b + recoil - edge_factor*minus) / mass])

    y = np.zeros(4)
    steps = 700
    dt = stop / steps
    for _ in range(steps):
        r1 = rates(y)
        r2 = rates(y + dt * r1 / 2)
        r3 = rates(y + dt * r2 / 2)
        r4 = rates(y + dt * r3)
        y += dt * (r1 + 2*r2 + 2*r3 + r4) / 6

    a, b, va, vb = y
    edge = np.hypot(rest + a, rest + b) / 2
    passive_energy = (mass * (va**2 + vb**2) / 4 + 2*k*(edge-side)**2
                      + h*(a*a+b*b)/2 + extra*(a-b)**2/2)
    assert abs(force*a - passive_energy) < 2e-19
    return float(a - b), float(passive_energy)


def calculate():
    new = read(HERE / "inputs.json")
    frame, heat = (read(HERE / new[k]) for k in ("frame", "thermal"))
    cal, hold = frame["calibration"], frame["holdout"]
    spec = new["spectrum"]
    f = -spec["gap_difference_high_minus_low_J"] / spec["calibration_span_m"]
    ef = spec["absolute_halfwidth_difference_J"] / spec["calibration_span_m"]
    number = spec["excited_count"]
    m, L = frame["node_mass_kg"], frame["side_m"]
    low, high, err = (cal[k] for k in ("rectangle_rad_s", "breathing_rad_s",
                                         "shared_frequency_halfwidth_rad_s"))
    r, er = heat["observed_work_ratio"], heat["ratio_halfwidth"]
    t, et = hold["clock_s"], hold["clock_halfwidth_s"]
    k, h, extra, freq2 = shape_constants(m, low, high, r)
    high2 = shape_constants(m, low+err, high+err, r-er)[3]
    low2 = shape_constants(m, low-err, high-err, r+er)[3]
    assert sqrt(high2)*(t+et) < pi
    k_min = m * (low-err)**2 / 2
    k_max = m * (low+err)**2 / 2
    h_min = m * ((high-err)**2 - (low+err)**2) / 2
    ruler = hold["differential_ruler_halfwidth_m"]
    hardware = 1e-6 * new["fixture"]["unmodelled_hardware_allowance_um"]
    zero_excited = spec["gap_at_zero_J"] * number
    assert 0 < zero_excited < new["energy"]["energy_store_J"]
    p = new["partner"]["P_B1"]
    assert p == 0.5
    results = {}
    for label, eta in new["candidates"].items():
        transfer = 1 - eta
        F = f*number*transfer
        Fmin, Fmax = (f-ef)*number*transfer, (f+ef)*number*transfer
        side_span = Fmax / sqrt(k_min*h_min)
        nonlinear = (0.5*(t+et)**2*(2*k_max/m)*side_span/(L-side_span)*3*Fmax/h_min)
        extra_error = nonlinear + ruler + hardware
        lo = 2*Fmin/m*response(high2,t-et) - extra_error
        hi = 2*Fmax/m*response(low2,t+et) + extra_error
        fixed, _ = rhombus(m,L,k,h,extra,F,t)
        assert lo < fixed < hi
        threshold = hold["decision_threshold_m"]
        assert (lo > threshold) or (hi < threshold)
        stop = t if lo > threshold else hold["alternate_release_s"]
        _, residual = rhombus(m,L,k,h,extra,F,stop)
        results[label] = dict(force_N=F, linear_D1_um=2*F/m*response(freq2,t)*1e6,
                              D1_um=fixed*1e6,D0_um=0,
                              D1_interval_um=[lo*1e6,hi*1e6],
                              covariance_B_D_um=p*(1-p)*fixed*1e6,
                              nonlinear_bound_um=nonlinear*1e6, release_B1_s=stop,
                              unconditioned_early_release_fraction=p if lo > threshold else 0,
                              release_recovered_ideal_J=zero_excited-residual,
                              retained_mechanical_energy_nJ=residual*1e9)
    # For an arbitrary active fraction times angular transfer in [0,1],
    # the full-strength nonlinear allowance is conservative uniformly.
    uniform_err = ruler + hardware + results["axial_eta"]["nonlinear_bound_um"]*1e-6
    max_acc = 2 * number * (f+ef) / m
    min_acc = 2 * number * (f-ef) / m
    below = (threshold-uniform_err)/(max_acc*response(low2,t+et))
    above = (threshold+uniform_err)/(min_acc*response(high2,t-et))
    assert 0.5 < below < above < 1
    return dict(single_gap_force_N=f, energy_all_excited_J=zero_excited,
                ground_branch_readout_interval_um=[-(ruler+hardware)*1e6,(ruler+hardware)*1e6],
                early_release_guaranteed_above_transfer=above,
                early_release_excluded_below_transfer=below,
                P_B1=p, independent_label_covariance_um=0, conditional=results)


def verify(now, then):
    if isinstance(now, dict):
        assert now.keys()==then.keys()
        for key, value in now.items():
            verify(value, then[key])
    elif isinstance(now, list):
        assert len(now)==len(then)
        for a,b in zip(now,then):
            verify(a,b)
    else:
        assert isclose(now, then, rel_tol=3e-9, abs_tol=1e-30),(now,then)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    expected = HERE / "results.json"
    answer = calculate()
    if parser.parse_args().check:
        verify(answer,read(expected))
        print("Round 3671 geometric and energy predictions checked")
    else:
        expected.write_text(json.dumps(answer, indent=2)+"\n",encoding="utf-8")
