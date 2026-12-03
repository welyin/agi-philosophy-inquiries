"""Prepare the conditional-gap cell with signed energy coordinates and real stock."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
import hashlib
from itertools import product
import json
from math import comb, log
from pathlib import Path


HERE = Path(__file__).resolve().parent


def ledger(state):
    old, fair, battery, target = state
    return old+target, battery+target


def swap_energy_matched(state, maximum):
    old, fair, battery, target = state
    if fair and old and not target and battery:
        return 0, fair, battery-1, 1
    if fair and not old and target and battery < maximum:
        return 1, fair, battery+1, 0
    return state


def high_gap_source(maximum):
    states = list(product(range(2), range(2), range(maximum+1), range(2)))
    outputs = [swap_energy_matched(state, maximum) for state in states]
    assert len(set(outputs)) == len(states)
    assert all(ledger(i)==ledger(o) and swap_energy_matched(o,maximum)==i
               for i,o in zip(states,outputs))
    raw = defaultdict(F)
    accepted_battery = defaultdict(F)
    for old, fair, battery in product(range(2),range(2),range(1,maximum+1)):
        weight = (F(2,7) if old else F(5,7))/(2*maximum)
        initial = old,fair,battery,0
        new = swap_energy_matched(initial,maximum)
        accepted = not old or fair
        raw[bool(accepted),new[3]] += weight
        if accepted:
            accepted_battery[new[2]] += weight
    assert raw == {(True,0):F(5,7), (True,1):F(1,7), (False,0):F(1,7)}
    total = raw[True,0]+raw[True,1]
    hot = raw[True,1]/total
    distance = sum(abs(accepted_battery[n]/total-(F(1,maximum) if n else 0))
                   for n in range(maximum+1))/2
    assert hot == F(1,6) and distance == hot/maximum
    return {
        "J_battery_max":maximum, "success_per_attempt":str(total),
        "excitation_per_success":str(hot), "J_quanta_paid_per_attempt":str(raw[True,1]),
        "conditioned_battery_marginal_trace_distance":str(distance),
    }


def pair_readout(hot_pair):
    recoil = F(8,9)
    marginals = [sum(p*occupation[i] for occupation,p in hot_pair.items()) for i in (0,1)]
    assert marginals == [F(1,6)]*2 and sum(hot_pair.values())==1
    single = recoil*(1-marginals[0])
    both = recoil**2*hot_pair[0,0]
    return {"single_recoil":str(single), "double_recoil":str(both),
            "double_hot":str(hot_pair.get((1,1),0))}


def calculate():
    inputs = json.loads((HERE/"inputs.json").read_bytes())
    assert F(*inputs["base_material_hot_odds"]) == F(2,5)
    assert F(*inputs["shifted_material_hot_odds"]) == F(1,5)
    independent = {(i,j):F(1 if i else 5,6)*F(1 if j else 5,6)
                   for i,j in product(range(2),repeat=2)}
    one = {(0,0):F(2,3),(1,0):F(1,6),(0,1):F(1,6)}
    pair_a,pair_b = pair_readout(independent),pair_readout(one)
    difference = F(pair_a["double_recoil"])-F(pair_b["double_recoil"])
    assert difference == F(16,729)
    n = 2
    supplied = sum(comb(n,j)*F(1,6)**j*F(5,6)**(n-j) for j in range(2))
    assert supplied == F(35,36) and independent[1,0]/supplied==F(1,7)
    return {
        "J_over_base_gap":round(log(2)/log(2.5),12),
        "nearest_integer_gap_mismatch_for_one_target_in_base_units":round(1-log(2)/log(2.5),12),
        "explicit_energy_preserving_permutations":[high_gap_source(k) for k in (1,3,12)],
        "independent_pair":pair_a,"one_J_stock_matched_marginals":pair_b,
        "double_recoil_gap":str(difference),"strict_error_budget_each":str(difference/2),
        "abort_if_second_payment_unavailable":{
            "two_preparations_ready":str(supplied),"postselected_marginal_hot":str(F(1,7)),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    data=(json.dumps(calculate(),indent=2)+"\n").encode("utf-8")
    output=HERE/"independent_results.json"
    if args.check:
        if output.read_bytes()!=data:
            raise SystemExit("stored results differ")
    else:
        output.write_bytes(data)
    print("2065 conditional-gap supply",hashlib.sha256(data).hexdigest()[:12])
