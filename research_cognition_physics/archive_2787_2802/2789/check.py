"""Enumerate a buffered, exactly energy-matched permutation and its reset control."""
import argparse
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def shannon(values):
    return -sum(x*math.log(x) for x in values if x>0)


def check():
    cfg = read(HERE / "inputs.json")
    original = read(HERE / cfg["exchange_model"])
    module = read(HERE / cfg["module_model"])
    a = original["low_gap"]
    b = module["rest_gap"]
    unit = cfg["cell_rest_unit"]
    beta = -math.log(original["low_reference_ratio"])/a
    levels = np.array([0., a, a+b])
    ref = np.exp(-beta*levels)
    ref = ref/ref.sum()
    frac = ref[2]/(ref[1]+ref[2])
    states = list(product(range(3), range(2), range(2)))
    h = {x:round((levels[x[0]] + a*x[1] + b*x[2])/unit) for x in states}
    assert max(h.values()) == original["reserve_ticks"]
    low, high = cfg["initial_cell"], cfg["highest_cell"]
    assert low>=max(h.values()) and high-low>=max(h.values())
    results = []
    for p in cfg["independent_low_populations"]:
        prob = {x:ref[x[0]]*(p if x[1] else 1-p)*(frac if x[2] else 1-frac) for x in states}
        # Rearrange the whole unknown input by a fixed order selected before trials.
        mapping = dict(zip(sorted(states,key=lambda x:(-prob[x],x)), sorted(states,key=lambda x:(x[2],x))))
        assert len(set(mapping.values())) == len(states)
        entries = set()
        for n in range(high+max(h.values())+1):
            sector = [x for x in states if 0<=n-h[x]<=high]
            for x in sector:
                y = mapping[x] if len(sector)==len(states) else x
                k0, k1 = n-h[x], n-h[y]
                assert h[x]+k0==h[y]+k1 and 0<=k1<=high
                entries.add((y,k1))
        assert len(entries)==len(states)*(high+1)
        floor = sum(prob[x] for x in states if mapping[x][2])
        assert math.isclose(floor,sum(sorted(prob.values())[:6]),abs_tol=1e-14)
        two_step = ref[2]+(1-p)*frac*(1-ref[2])
        assert two_step >= floor-1e-12
        results.append({"p":p,"minimum_safe_bad":floor,"two_original_contacts_bad":two_step,
                        "saturation_gap":two_step-floor, "optimal_output_rank":6})
    def reset_swap(j, mark, k):
        next_cell = k + 8*(j-mark)
        return (mark,j,next_cell) if 0 <= next_cell <= high else (j,mark,k)

    for j,mark,k in product(range(2),range(2),range(high+1)):
        after = reset_swap(j,mark,k)
        assert reset_swap(*after) == (j,mark,k)
        assert 8*after[0]+after[2]==8*j+k
    reset_gain = frac*b
    rel_final = -math.log(1-frac)
    hd = shannon([frac,1-frac])
    assert abs(-beta*reset_gain-(-hd+rel_final))<1e-13
    # The original module reserve contains 8*(1-j) quanta and hence records j.
    # Track the work ladder, the new bit and the dormant reserve on each branch.
    outside_before, outside_after = defaultdict(float), defaultdict(float)
    for x in states:
        r,i,j = x
        probability = ref[r]*(.45 if i else .55)*(frac if j else 1-frac)
        reserve_c = 18 - round(levels[r]/unit) - 5*i
        reserve_d = 8*(1-j)
        out_d,out_mark,k1 = reset_swap(j,0,low)
        assert out_d==0 and out_mark==j
        outside_before[(r,i,reserve_c,reserve_d,0,low)]+=probability
        outside_after[(r,i,reserve_c,reserve_d,j,k1)]+=probability
        assert h[x]+low==h[(r,i,0)]+k1
        assert reset_swap(out_d,out_mark,k1)==(j,0,low)
    assert abs(shannon(outside_before.values())-shannon(outside_after.values()))<1e-13
    def edge_flip(j, k):
        k1=k+(8 if j else -8)
        return (1-j,k1) if 0<=k1<=high else (j,k)

    assert [edge_flip(j,low)[0] for j in range(2)] == [1,0]
    assert [edge_flip(j,0) for j in range(2)] == [(0,0),(0,8)]
    next_excitation = sum((frac if first else 1-frac)*(frac if later else 1-frac)
                          *reset_swap(later,first,low+8*first)[0]
                          for first,later in product(range(2),repeat=2))
    assert math.isclose(next_excitation,frac)
    return {"beta":beta,"R":ref.tolist(),"initial_D_excited":frac,"cases":results,
            "all_boundary_inputs_checked_per_gate":len(states)*(high+1),
            "paid_initial_rest_energy_ladder":cfg["ladder_bare_rest"]+unit*low,
            "clean_reset_mean_ladder_energy":reset_gain,"clean_reset_D_bad":0,
            "inverse_mean_ladder_energy":-reset_gain,"one_bit_entropy_after":hd,
            "reused_mark_next_D_excited":next_excitation,"empty_ladder_flip_outputs":[edge_flip(j,0) for j in range(2)],
            "relative_entropy_ground_vs_initial_D":rel_final,
            "one_effective_rest_cell_to_lab_factor":90/math.sqrt(8000)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    result = check()
    out = HERE / "results.json"
    if args.write:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        def close(x,y):
            if isinstance(x,dict):
                assert x.keys()==y.keys()
                for key in x:
                    close(x[key],y[key])
            elif isinstance(x,list):
                assert len(x)==len(y)
                for a,b in zip(x,y):
                    close(a,b)
            else:
                np.testing.assert_allclose(x,y,atol=1e-12,rtol=1e-12)
        close(result,read(out))
    print(json.dumps(result))
