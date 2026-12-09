"""Signed sixth path moment and fixed-record finite-time recoil, untruncated oscillators."""
import argparse
from collections import deque
from itertools import combinations, permutations
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = runpy.run_path(str(HERE.parent / "3217" / "check.py"))
RING = [99,12,13,87,84,97]
G = 0.08
OMEGA = 128
ROTOR_COST = 0.10
T = .01
NORM_BOUND = (6+math.sqrt(2))*G


def transport(word, i):
    j = (i+1)%6
    if word[i] == word[j]:
        return None
    s = list(word)
    s[i], s[j] = s[j], s[i]
    return "".join(s)


def preparation(start, end):
    # Excluding the tagged bond preserves both rotor momenta during preparation.
    queue=deque([(start,[])])
    seen={start}
    while queue:
        w, seq=queue.popleft()
        if w == end:
            return seq
        for i in range(1,6):
            v=transport(w,i)
            if v is not None and v not in seen:
                queue.append((v,seq+[i]))
                seen.add(v)
    raise AssertionError("no preparation on the untagged path")


def positive_paths(word):
    valid=[]
    for seq in permutations(range(6)):
        s=word
        m=0
        steps=[(s,m)]
        for i in seq:
            if s[i] != "1" or s[(i+1)%6] != "0":
                break
            s=transport(s,i)
            m += int(i==0)
            steps.append((s,m))
        else:
            assert (s,m)==(word,1)
            valid.append(steps)
    return valid


def graph_counts(word):
    # Unrestricted forward and backward hopping, independent of the permutation proof.
    distribution={(word,0):1}
    output=[]
    for _ in range(8):
        distribution2={}
        for (w,m),n in distribution.items():
            for i in range(6):
                after=transport(w,i)
                if after is None:
                    continue
                recoil = (1 if w[0]=="1" else -1) if i==0 else 0
                key=(after,m+recoil)
                distribution2[key]=distribution2.get(key,0)+n
        distribution=distribution2
        output.append([distribution.get((word,-1),0),distribution.get((word,1),0)])
    return output


def embed(seed,w):
    bits=seed
    for i,d in enumerate(w):
        bits=(bits&~(1<<RING[i]))|(int(d)<<RING[i])
    return bits


def rows(background):
    seed,_=OLD["prepare"](background)
    original="".join(str((seed>>i)&1) for i in RING)
    assert original=="100101"
    assert all(not (OLD["MASK"]>>i)&1 for i in RING)
    rows={}
    for w in (original,"010101","111000"):
        seq=preparation(original,w)
        paths=positive_paths(w)
        order=graph_counts(w)
        assert all(a==[0,0] for a in order[:5]+[order[6]])
        assert order[5]==[len(paths)]*2
        configs=set(state for path in paths for state in path)
        _,_,f0,e0=OLD["static"](embed(seed,w),3)
        worst=0
        for z,m in configs:
            bits=embed(seed,z)
            _,_,f,e=OLD["static"](bits,3)
            assert np.array_equal(OLD["static"](bits^OLD["MASK"],3)[2],f)
            d2=float((f-f0)@(f-f0))
            rms=math.sqrt((e+ROTOR_COST*m*m-e0+d2/2)**2 + OMEGA*d2/2)
            worst=max(worst,rms)
        amp=len(paths)*(G*T)**6/math.factorial(6)
        tail=math.exp(NORM_BOUND*T)*(NORM_BOUND*T)**8/math.factorial(8)
        err=T*worst+tail/amp
        assert err<1
        rows[w]={"untagged_preparation_ring_steps":seq,
                 "cw_return_paths_at_order_6":len(paths),
                 "counts_minus_plus_at_orders_6_7_8":order[5:],
                 "sixth_moment_Jzz6":len(paths)*G**6,
                 "all_intermediate_RMS_upper_Jzz":worst,
                 "full_amplitude_error_relative_to_leading":err,
                 "strict_positive_recoil_ground_and_record_probability_bounds":
                     [(amp*(1-err))**2,(amp*(1+err))**2]}
    assert rows["111000"]["strict_positive_recoil_ground_and_record_probability_bounds"][1] < rows[original]["strict_positive_recoil_ground_and_record_probability_bounds"][0]
    assert rows[original]["strict_positive_recoil_ground_and_record_probability_bounds"][1] < rows["010101"]["strict_positive_recoil_ground_and_record_probability_bounds"][0]
    return rows


def compute():
    all_six={}
    for occ in combinations(range(6),3):
        w="".join(str(int(i in occ)) for i in range(6))
        n=len(positive_paths(w))
        all_six[str(n)]=1+all_six.get(str(n),0)
    assert sum(all_six.values())==20
    for j in range(1,6):
        # Count on each side of the cut: net crossing on the tagged bond is
        # determined by signed occupancy change on the intervening sites.
        for occ in combinations(range(6),3):
            w="".join(str(int(i in occ)) for i in range(6))
            for i in range(6):
                v=transport(w,i)
                if i==j or v is None:
                    continue
                delta=sum(map(int,v[1:j+1]))-sum(map(int,w[1:j+1]))
                kick=((1 if w[0]=="1" else -1) if i==0 else 0)
                assert delta==kick
    return {"ring_edge_ids":RING,"time_hbar_over_Jzz":T,"rotor_pair_cost_Jzz_m2":ROTOR_COST,
            "histogram_count_to_number_of_three_arrow_words":all_six,
            "single_untagged_missing_link_record_return_forbids_kick":True,
            "backgrounds":{key:rows(value) for key,value in OLD["INP"]["background_preparations"].items()}}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return float(f"{x:.10g}") if isinstance(x,float) else x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=rounded(compute())
    path=HERE/"independent_results.json"
    if args.check:
        assert out==json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print("3223 exact signed return and finite-time support bound verified")

