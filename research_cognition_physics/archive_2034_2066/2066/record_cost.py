"""Accessible heat bins at fixed complete geometry path of a closed thermal cycle."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent


def single_block():
    old = runpy.run_path(str(HERE.parent/"2065/check.py"))
    states = [(0,0), (1,0), (1,1), (0,1)]
    heat = [F(2,7),F(1,6)]
    kernels = {name:old["transition"](states,heat,heat,weight) for name,weight in [("M",1),("B",0)]}
    paths = {(0,0):F(1)}  # current joint state index, signed number of large-gap boundary jumps
    for port,required_j in zip("MBMBM", (0,1,1,0,0)):
        new = {}
        for (a,count),weight in paths.items():
            i,j = states[a]
            for b,rate in enumerate(kernels[port][a]):
                ii,jj = states[b]
                if rate == 0 or jj != required_j:
                    continue
                increment = i*(jj-j) if port=="B" else 0
                key = (b,count+increment)
                new[key] = new.get(key,F(0))+weight*rate
        paths = new
    return {d:p for (state,d),p in paths.items() if state==0}


def calculate():
    weights=single_block()
    assert set(weights)=={-1,0,1} and weights[1]==weights[-1]>0
    spectrum={0}
    cases={}
    for n in range(1,65):
        spectrum={x+d for x in spectrum for d in weights}
        assert spectrum==set(range(-n,n+1))
        if n in (1,4,8,16,64):
            cases[str(n)]={"different_heats":len(spectrum),"minimum_bits_exact":(len(spectrum)-1).bit_length(),
                           "best_worst_error_without_an_extra_read_in_J":n}
    bins_at_64={str(delta):math.ceil(129/(1+math.floor(2*delta))) for delta in [F(1,3),F(1),F(3,2)]}
    return {"one_block_weight_before_recoil":{str(d):str(p) for d,p in weights.items()},
            "same_complete_geometry":cases, "offline_required_codewords_for_given_error_in_J_at_64_blocks":bins_at_64}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(calculate(),indent=2)+"\n").encode()
    target=HERE/"record_cost_results.json"
    if args.check:
        assert json.loads(target.read_bytes())==json.loads(data)
    else:
        target.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
