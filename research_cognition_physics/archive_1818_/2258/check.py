"""Check two independent additive balances on the very same finite reactions."""
import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE/"inputs.json").read_bytes())
LEVELS = [tuple(level) for level in DATA["child_levels_energy_charge"]]
LAST = DATA["bank_highest_rung"]
DIMS = (2, len(LEVELS), len(LEVELS), LAST+1, 2)
SLOTS = list(itertools.product(*(range(d) for d in DIMS)))
LABELS = [(station, level) for station, dim in enumerate(DIMS) for level in range(1, dim)]


def named_totals(state):
    parent, left, right, bank, coin = state
    ea, za = LEVELS[left]
    eb, zb = LEVELS[right]
    return (DATA["parent_gap"]*parent+ea+eb+bank+DATA["coin_gap"]*coin,
            za+zb, 2*parent+int(left!=0)+int(right!=0))


def exchanges(state):
    p,a,b,w,d = state
    if d == 1 and w < LAST:
        yield "unit", (p,a,b,w+1,0)
    if a and b == 0:
        yield "transfer", (p,0,a,w,d)
    for station, level in ((1,a),(2,b)):
        energy, charge = LEVELS[level]
        if energy == 5 and w == 0:
            next_state = list(state)
            next_state[station] = LEVELS.index((2,charge))
            next_state[3] = 3
            yield "three_quanta", tuple(next_state)
    if p == 1 and a == b == 0:
        for i,(energy,charge) in enumerate(LEVELS[1:],1):
            j = LEVELS.index((DATA["parent_gap"]-energy,-charge))
            yield "split", (0,i,j,w,d)
    if p == 1 and w == 0:
        yield "bypass", (0,a,b,DATA["parent_gap"],d)


def source_row(initial, final):
    return tuple(int(final[station]==level)-int(initial[station]==level)
                 for station,level in LABELS)


def exact_rank(rows):
    pivots = {}
    for r in sorted(rows):
        row = list(map(F,r))
        for j in sorted(pivots):
            if row[j]:
                row = [x-row[j]*v for x,v in zip(row,pivots[j])]
        if any(row):
            j = next(j for j,x in enumerate(row) if x)
            pivots[j] = [x/row[j] for x in row]
    return len(pivots)


def run():
    edges = [(s,t,kind) for s in SLOTS for kind,t in exchanges(s)]
    rows = {kind:{source_row(s,t) for s,t,k in edges if k == kind}
            for kind in sorted({k for _,_,k in edges})}
    common = set.union(*(v for k,v in rows.items() if k != "bypass"))
    ranks = [exact_rank(common),exact_rank(common | rows["bypass"])]
    assert [len(LABELS)-rank for rank in ranks] == [3,2]
    # Compare complete, normalized populations and baseline-subtracted source values.
    totals = {s:np.array(named_totals(s)) for s in SLOTS}
    source_coeffs = np.array(DATA["illustrative_source_per_energy_charge_occupation"])
    thermal_coeffs = np.array(DATA["illustrative_thermal_log_cost_per_energy_charge_occupation"])
    raw = {s:np.exp(-n@thermal_coeffs) for s,n in totals.items()}
    normalisation = sum(raw.values())
    population = {s:v/normalisation for s,v in raw.items()}
    source = {s:n@source_coeffs for s,n in totals.items()}
    residual = set()
    for s,t,kind in edges:
        assert all(t[i] in range(DIMS[i]) for i in range(5))
        assert np.array_equal(totals[s][:2], totals[t][:2])
        if kind == "bypass":
            ratio = population[s]/population[t]
            difference = source[s]-source[t]
            residual.add((round(ratio,10),round(difference,10)))
        else:
            assert np.isclose(population[s],population[t],rtol=1e-12,atol=0)
            assert np.isclose(source[s],source[t])
    assert residual == {(0.5,round(2/3,10))}
    thermal_coeffs[2] = source_coeffs[2] = 0
    for s,t,_ in edges:
        delta = totals[s]-totals[t]
        assert abs(delta@source_coeffs)+abs(delta@thermal_coeffs) < 1e-12
    # The two alternatives have the same stand-alone energy at each location.
    k_left, k_right = DATA["illustrative_probe_kernels"]
    def signal(a,b):
        return sum(k*(source_coeffs[0]*e+source_coeffs[1]*z)
                   for k,(e,z) in ((k_left,a),(k_right,b)))
    values = [signal((5,1),(2,-1)), signal((5,-1),(2,1))]
    assert np.isclose(values[0]-values[1],2*source_coeffs[1]*(k_left-k_right))
    return {"complete_states":len(SLOTS), "additive_unknowns":len(LABELS),
            "elementary_constraints_by_contact":{k:len(v) for k,v in rows.items()},
            "physical_edges_including_spectators":len(edges),
            "constraint_ranks_before_and_after":ranks,
            "independent_directions_before_and_after":[3,2],
            "neutral_bypass_forward_over_reverse_before_rebalance":list(residual)[0][0],
            "parent_minus_bank_source_before_rebalance":list(residual)[0][1],
            "opposite_charge_readings_in_conditional_probe_units":values,
            "charge_odd_probe_difference":values[0]-values[1]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    output = HERE/"results.json"
    data = (json.dumps(run(),indent=2)+"\n").encode()
    if parser.parse_args().check:
        if json.loads(output.read_bytes()) != json.loads(data):
            raise ValueError("Changed joint invariant checks")
    else:
        output.write_bytes(data)
    print("2258 same material two balances",hashlib.sha256(data).hexdigest()[:12])
