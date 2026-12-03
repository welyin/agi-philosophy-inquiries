"""Exact-rank audit of the finite two-species collision and joint-bank protocols."""
import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GRID = tuple(range(-4,5))
WIDTH = len(GRID)


def energy(i,j):
    return 2*i*i+j*j


def channel(i,j,s):
    if i+s not in GRID or j-s not in GRID:
        raise ValueError("outside the registered matter grid")
    work = energy(i+s,j-s)-energy(i,j)
    assert work == 2*s*(2*i-j)+3*s*s
    coeff = [0]*(2*WIDTH)
    for species, pin, pout in ((0,i,i+s),(1,j,j-s)):
        coeff[species*WIDTH+GRID.index(pout)] += 1
        coeff[species*WIDTH+GRID.index(pin)] -= 1
    return work,coeff


def difference(a,b):
    return [u-v for u,v in zip(a,b)]


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def exact_rank(rows):
    reduced = {}
    for row in rows:
        current = [Fraction(x) for x in row]
        for pivot, base in sorted(reduced.items()):
            factor = current[pivot]
            if factor:
                current = [u-factor*v for u,v in zip(current,base)]
        first = next((i for i,v in enumerate(current) if v),None)
        if first is not None:
            factor = current[first]
            reduced[first] = [x/factor for x in current]
    return len(reduced)


def combined(program):
    use = [channel(*item) for item in program]
    return {"works":[p[0] for p in use], "vector":[sum(t) for t in zip(*[p[1] for p in use])]}


def measure_supply(supplier, steps):
    bills=[supplier]
    for step in steps:
        bills.append(bills[-1]-step)
    assert min(bills)>=0
    return bills


def calculate():
    elastic = []
    charges = defaultdict(list)
    for i in GRID:
        for j in GRID:
            for step in range(1,WIDTH):
                if i+step in GRID and j-step in GRID:
                    w,row = channel(i,j,step)
                    if w == 0:
                        assert step % 2 == 0
                        elastic.append(row)
                    if step == 1:
                        charges[w].append(row)
    equal_bills = [difference(r,g[0]) for g in charges.values() for r in g[1:]]
    base = [[1]*WIDTH+[0]*WIDTH,[0]*WIDTH+[1]*WIDTH,
            list(GRID)*2,[2*i*i for i in GRID]+[j*j for j in GRID]]
    parity_c = [0]*WIDTH+[j%2 for j in GRID]
    parity_a = [i%2 for i in GRID]+[0]*WIDTH
    assert exact_rank(base+[parity_c])==5
    assert all(dot(row,rule)==0 for row in elastic for rule in base+[parity_a,parity_c])
    assert all(dot(row,rule)==0 for row in equal_bills for rule in base+[parity_c])
    one=channel(0,0,1)
    two=channel(1,2,1)
    assert one[0]==two[0]==3
    a_test=difference(one[1],two[1])
    assert dot(a_test,parity_a)==2
    packs=[(0,1),(0,1),(0,-1),(0,0)]
    protocols=[[1,1,-1,0],[0,0,0,1]]
    audits=[]
    totals=[]
    for which,steps in enumerate(protocols):
        turns=[(*p,s) for p,s in zip(packs,steps) if s]
        summary=combined(turns)
        end=[(i+s,j-s) for (i,j),s in zip(packs,steps)]
        costs=summary["works"]
        audits.append({"program":which,"individual_transfers":steps,
                       "initial_pairs":packs,"final_pairs":end,"work_units":costs,
                       "one_bank_balance":measure_supply(21,costs),
                       "total_mechanical_momentum_in_out":[sum(i+j for i,j in packs),
                                                           sum(i+j for i,j in end)],
                       "matter_energy_in_out":[sum(energy(i,j) for i,j in packs),
                                               sum(energy(i,j) for i,j in end)],
                       "delta_odd_C_count":dot(summary["vector"],parity_c)})
        totals.append(summary["vector"])
    last=difference(*totals)
    assert all(dot(last,x)==0 for x in base)
    assert dot(last,parity_c)==-4
    ranks=[exact_rank(elastic),exact_rank(elastic+equal_bills),exact_rank(elastic+equal_bills+[last])]
    assert ranks==[8,13,14]
    assert [x["delta_odd_C_count"] for x in audits]==[-3,1]
    # Arbitrary bank character per rung. Route phases telescope to identical endpoints.
    angle=lambda n: n*n*n-9*n
    bank_changes=[sum(angle(n1)-angle(n0) for n0,n1 in zip(a["one_bank_balance"],
                                                            a["one_bank_balance"][1:]))
                  for a in audits]
    assert bank_changes[0]==bank_changes[1]
    return {"model_momentum_indices":GRID,"mass_ratio_C_to_A":2,
            "elastic_undirected_channels":len(elastic),"all_plus_one_paid_channels":sum(map(len,charges.values())),
            "distinct_plus_one_work_units":sorted(charges),"equal_work_differences":len(equal_bills),
            "matrix_ranks":ranks,"numbers_of_remaining_real_character_parameters":[2*WIDTH-r for r in ranks],
            "different_A_parity_single_tests":[[0,0,1],[1,2,1]],"both_single_costs":3,
            "double_phase_for_A_offset_2pstar_at_X_pi_hbar_over_4pstar":"pi",
            "four_pair_programs":audits,"equal_bank_character_changes_example":bank_changes,
            "double_phase_for_C_offset_2pstar_at_X_pi_hbar_over_8pstar":"-pi"}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(calculate(),ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode("utf-8")
    target=ROOT/"independent_results.json"
    if args.check:
        if target.read_bytes()!=data:
            raise SystemExit("stored results differ")
    else:
        target.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])


if __name__=="__main__":
    main()
