"""Joint syndrome apparatus: compressed coherent masks, cut ranks and flagged recovery."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


GROUPS = (7, 56, 448)
GENERATORS = [(0, pair << s) for s in (0,3,6) for pair in (3,6)]
GENERATORS += [(GROUPS[0] | GROUPS[1], 0), (GROUPS[1] | GROUPS[2], 0)]
INDEX = np.arange(512)
SIGN = np.array([(-1)**word.bit_count() for word in range(512)])


def elements():
    elements = [(0,0)]
    for x,z in GENERATORS:
        assert all((z&u).bit_count() % 2 == 0 for u,v in elements)
        elements.extend([(x^u,z^v) for u,v in elements])
    assert len(set(elements))==256
    return elements


def cut_cost(cut, elements):
    right = cut^511
    # Rank through the number of distinct right-side rows of the mask matrix.
    neighbors = {}
    for x,z in elements:
        neighbors.setdefault((cut&x,cut&z),set()).add((right&x,right&z))
    rows = set(frozenset(v) for v in neighbors.values())
    assert sum(len(v) for v in rows)==len(set.union(*neighbors.values()))
    assert all(len(v)==len(next(iter(rows))) for v in rows)
    rank = len(rows)
    left_only = sum(not ((x|z)&right) for x,z in elements)
    right_only = sum(not ((x|z)&cut) for x,z in elements)
    assert rank*left_only*right_only==256
    entangled_pairs = rank.bit_length()-1
    assert rank==2**entangled_pairs
    split = any((g&cut) and (g&right) for g in GROUPS)
    assert (entangled_pairs==1) == (not split)
    return entangled_pairs


def pauli(x,z,state):
    return SIGN[(INDEX^x)&z,None]*state[INDEX^x]


def syndrome(a,b):
    # a,b are X-readings on the two auxiliaries, not Pauli error coordinates.
    return sum(((int((a&x).bit_count()+(b&z).bit_count()))%2)<<i
               for i,(x,z) in enumerate(GENERATORS))


def transfer(elements):
    old = np.zeros((512,2),complex)
    for i in range(8):
        w = sum(GROUPS[b] for b in range(3) if (i>>b)&1)
        old[w] = [1/4, (-1)**i.bit_count()/4]
    assert np.allclose(old.conj().T@old,np.eye(2)/2)
    assert all(np.array_equal(pauli(x,z,old),old) for x,z in elements)
    # A local unitary error (I+iX+iY+iZ)/2 on the center leaf of block two.
    error = 1<<4
    terms = [(0,0,1.),(error,0,1j),(error,error,-1.),(0,error,1j)]
    state = sum(coef*pauli(x,z,old) for x,z,coef in terms)/2
    branches = []
    for u,v,coef in terms:
        a,b = v,u
        output = sum(SIGN[x&a]*SIGN[z&b]*pauli(x,z,state) for x,z in elements)/8192
        recovered = pauli(u,v,output)*SIGN[u&v]
        assert np.array_equal(recovered,coef*old/64)
        one_label = float(np.vdot(output,output).real)
        branches.append(dict(syndrome=syndrome(a,b),probability_all_masks=1024*one_label))
    assert len({x["syndrome"] for x in branches})==4
    assert sum(x["probability_all_masks"] for x in branches)==1.
    return branches


def run():
    group = elements()
    histogram = Counter(cut_cost(mask,group) for mask in range(1,256))
    example = [1<<j for j in (0,2,3,5,6,8)]+[GROUPS[0],GROUPS[2]]
    costs = [cut_cost(mask,group) for mask in example]
    assert costs==6*[2]+2*[1]
    original = sum(sum(bool((x|z)&mask and (x|z)&(511^mask))
                       for x,z in GENERATORS) for mask in example)
    assert original==16
    frequency = Counter(syndrome(a,b) for a in range(512) for b in range(512))
    assert len(frequency)==256 and set(frequency.values())=={1024}
    return dict(round=2676,syndromes=len(frequency),labels_per_syndrome=1024,
                readout_bits=18,conditional_free_bits=10,
                cut_histogram={str(k):histogram[k] for k in sorted(histogram)},
                example_cut_bitmasks=example,tree_edge_bell_costs=costs,
                joint_mask_bell_supply=sum(costs),separate_mask_bell_supply=original,
                old_bell_recovery_branches=transfer(group),
                classical_control_syndrome_tv_error=1-1/256)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    data = run()
    payload = json.dumps(data,indent=2)+"\n"
    if args.check:
        if data != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("2676 independent results differ")
    else:
        path.write_text(payload,encoding="utf-8")
    print("2676 independent PASS",hashlib.sha256(payload.encode()).hexdigest()[:12])
