"""Character tests without using the main cohomology or beta code."""
import argparse
from collections import Counter
import cmath
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
N = 12
EXTRA_TEN = Counter((1,3,7,9,10,11))
FIVE = Counter((0,1))


def phase(char):
    return cmath.exp(2j*math.pi*(char % N)/N)


def spectrum(k):
    fundamental = [-2*k]*3+[3*k]*2
    pairs = Counter()
    for left,right in combinations(range(5),2):
        kind = "up_c" if right < 3 else "e_c" if left >= 3 else "Q"
        pairs[kind,(fundamental[left]+fundamental[right])%N] += 1
    charges = {}
    for (name,char),dim in sorted(pairs.items()):
        charges[name] = {"char":char,"component_dimension":dim,
                         "vectorlike_pairs":EXTRA_TEN[-char%N]}
    assert sum(d["component_dimension"] for d in charges.values()) == 10
    assert all(v["vectorlike_pairs"]==0 for v in charges.values())
    d,t = FIVE[-fundamental[3]%N],FIVE[-fundamental[0]%N]
    # Vector multiplets plus three complete generations, then vectorlike pairs.
    b = [6+d*Fraction(3,5)+t*Fraction(2,5),-6+6+d,-9+6+t]
    ratio = Fraction(b[1]-b[2],b[0]-b[1])
    return {"ten":charges,"doublet_pairs":d,"triplet_pairs":t,
            "N1_light_spectrum_b":list(map(str,b)),"slope_ratio":str(ratio)}


def holonomy(k,n):
    charges = [-2*k]*3+[3*k]*2
    fundamental = sum(phase(n*c) for c in charges)
    direct = sum(phase(n*(a-b)) for a in charges for b in charges)-1
    identity = abs(fundamental)**2-1
    assert abs(direct-identity) < 1e-11
    assert abs(direct/24-(1+math.cos(2*math.pi*5*k*n/N))/2)<1e-12
    adj = direct.real/24
    return {"adjoint_trace_per_state":adj,"singlet_return":adj**2,
            "hadamard_real_plus":(1+adj)/2,
            "separately_licensed_five_real":(fundamental/5).real,
            "separately_licensed_five_imag":(fundamental/5).imag}


def run():
    result = {}
    for k in (4,6,8):
        result[str(k)]={"spectrum":spectrum(k),"windings":{
            str(n):holonomy(k,n) for n in (1,2,3)}}
    assert result["4"]["spectrum"]["slope_ratio"]=="5/7"
    assert result["6"]["spectrum"]["slope_ratio"]=="5/16"
    for n in range(1,13):
        assert abs(holonomy(4,n)["adjoint_trace_per_state"]
                   -holonomy(8,n)["adjoint_trace_per_state"])<1e-12
    gap=abs(holonomy(6,2)["adjoint_trace_per_state"]-holonomy(4,2)["adjoint_trace_per_state"])
    result["second_winding_trace_gap"]=gap
    result["sufficient_strict_per_step_operator_error_ceiling"]=gap/4
    return result


def rounded(v):
    if isinstance(v,dict):
        return {k:rounded(a) for k,a in v.items()}
    if isinstance(v,float):
        return 0.0 if abs(v)<1e-13 else float(f"{v:.11g}")
    return v


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=HERE/"independent_results.json"
    result=rounded(run())
    if args.check:
        assert result == json.loads(out.read_text(encoding="utf-8"))
        print("3161 independent OK")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

