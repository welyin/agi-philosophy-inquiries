"""Charge-conditioned microwave delivery. Published inputs and proposed tests are separate."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path


HERE = Path(__file__).resolve().parent


def show(value):
    return round(float(value), 11) + 0.0


def one_photon_witness(n, x):
    t = x**n
    return (1 - t) * (t - x*x) / (x*(1-x)**2)


def lower_one_from_no_click(v1, v2, x):
    return ((1+x*x)*v1 - v2 - x*x) / (x*(1-x)**2)


def pair_examples():
    x = F(1, 2)
    residual = F(1, 1000)
    # Conditional on a true charge receipt. No examples here are published counts.
    aligned = {(0, 0): F(1,20), (1, 1): F(9,10), (2, 2): F(1,20)}
    apart = {(0, 1): F(1,20), (2, 1): F(1,20), (1, 0): F(1,20), (1, 2): F(1,20),
             (1, 1): F(4,5)}
    for n in range(40):
        assert one_photon_witness(n, x) <= int(n == 1)
    rows = {}
    for name, weights in (("coincident_deviations", aligned), ("disjoint_deviations", apart)):
        assert sum(weights.values()) == 1
        singles = []
        for index in range(2):
            mean = sum(p*n[index] for n, p in weights.items())
            assert mean == 1
            v1, v2 = (sum(p*y**n[index] for n, p in weights.items()) for y in (x,x*x))
            bound = lower_one_from_no_click(v1, v2, x)
            assert bound == F(9,10) and (v1,v2) == (F(41,80), F(89,320))
            singles.append([show(v1), show(v2), show(bound)])
        heldout = sum(p*x**(a+b) for (a,b),p in weights.items())
        rows[name] = {"single_vacuum_and_lower_one_each": singles,
                      "p_both_one": show(weights[(1,1)]), "heldout_joint_vacuum": show(heldout)}
    delta = rows["coincident_deviations"]["heldout_joint_vacuum"] - rows["disjoint_deviations"]["heldout_joint_vacuum"]
    assert abs(delta - 1/64) < 1e-14
    coeff = (2+x*x)/(x*(1-x)**2)
    return {"models": rows, "certified_pair_lower": .8,
            "per_arm_error_coefficient": show(coeff),
            "pair_lower_with_0_001_absolute_error_each_no_click_rate": show(F(4,5)-2*coeff*residual),
            "heldout_probability_separation": show(delta)}


def charge_side_information():
    # In each two-window block one net 2e goes through, and one whole
    # matched packet exits. In units of a whole packet, storage starts and ends at one.
    rows = {}
    for delay in (False, True):
        joint_success = 0
        read_patterns = {}
        for early in (0,1):
            charge = (early,1-early)
            output = charge[::-1] if delay else charge
            remaining = 1
            for h, pair in zip(charge, output):
                remaining += h-pair
                assert 0 <= remaining <= 2
                joint_success += h*pair
            assert remaining == 1
            read_patterns[str(output)] = .5
        rows["opposite_clock_window" if delay else "same_clock_window"] = {
            "charge_1_per_ready_window": .5, "pair_per_ready_window": .5,
            "joint_per_ready_window": joint_success/4,
            "both_output_time_patterns": read_patterns}
    return rows


def ringdown():
    # Energy (number) leak rates printed by Peugeot et al.; one/ns.
    ka, kb = .526, .451
    times_ns = (5.,10.,12.)
    limits = {}
    for t in times_ns:
        gone_a, gone_b = -math.expm1(-ka*t), -math.expm1(-kb*t)
        # All four cavity flags at shutoff. Zero occupation means already delivered.
        possibilities = [gone_a**a * gone_b**b for a in (0,1) for b in (0,1)]
        assert min(possibilities) == gone_a*gone_b
        limits[str(int(t))] = show(min(possibilities))
    return {"published_2021_kappa_per_ns": [ka,kb],
            "ideal_balance_pair_by_deadline_lower_after_shutoff": limits,
            "given_both_in_cavities_at_shutoff_probability_A_exits_first": show(ka/(ka+kb))}


def earlier_sample():
    k_b, h = 1.380649e-23, 6.62607015e-34
    frequency, fridge_t = 35e6, .015
    occupation = 1/math.expm1(h*frequency/(k_b*fridge_t))
    temperatures = [.014, .016]
    return {"Westig_2017_printed_parasitic_MHz":35, "fridge_mK":15,
            "printed_fridge_plus_minus_mK":1,
            "occupation_at_printed_temperature_endpoints":[
                show(1/math.expm1(h*frequency/(k_b*t))) for t in temperatures],
            "estimated_occupation_in_paper_approx":8, "Bose_occupation_from_fridge":show(occupation),
            "corrected_absorb_over_emit_one_sideband_if_thermal": show(occupation/(1+occupation))}


def run():
    return {"different_earlier_sample":earlier_sample(), "2021_device_new_tests":ringdown(),
            "charge_receipt_counterexample":charge_side_information(),
            "proposed_variable_efficiency_counts":pair_examples()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    data = (json.dumps(run(),indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if cli.parse_args().check:
        if json.loads(path.read_bytes()) != json.loads(data):
            raise SystemExit("2251 independent replay mismatch")
    else:
        path.write_bytes(data)
    print("2251 charge-conditioned delivery",hashlib.sha256(data).hexdigest()[:12])
