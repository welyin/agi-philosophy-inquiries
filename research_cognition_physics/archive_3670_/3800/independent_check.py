"""Verify remote pair purification and a two-copy counterexample with fixed one-copy data."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def admission(joint):
    # Labels 0,1,2,3 encode (bit,phase) in the Bell basis about Phi+.
    weights = np.zeros(4)
    for i, j in np.ndindex(4, 4):
        if i//2 == j//2:
            weights[2*(i//2)+((i%2) ^ (j%2))] += joint[i, j]
    success = float(weights.sum())
    return success, (weights/success).tolist()


def independent_step(f):
    q = (1-f)/3
    w = [f,q,q,q]
    p, output = admission(np.outer(w,w))
    assert abs(p-(f*f+2*f*q+5*q*q)) < 1e-12
    return p, output[0]


def route(start_f, pmark, error, meter, rate_error, cap):
    fidelity = start_f
    mean_cost = 1/pmark
    for k in range(cap+1):
        bell = 2*math.sqrt(2)*(4*fidelity-1)/3
        if bell-4*meter > 2:
            return {"first_stage_above_two":k,"F":fidelity,"S":bell,
                    "S_after_error":bell-4*meter,"mean_initial_pairs_per_output":mean_cost}
        p, next_f = independent_step(fidelity)
        if next_f <= fidelity:
            break
        mean_cost *= 2/(p-rate_error)
        fidelity = max(0., next_f-error)
    return None


def correlate(f):
    q=(1-f)/3
    joint=np.zeros((4,4))
    joint[0,0]=f-q
    joint[1,0]=joint[0,1]=q
    joint[2,2]=joint[3,3]=q
    assert min(joint.flatten()) >= 0
    assert np.allclose(joint.sum(axis=1),[f,q,q,q])
    assert np.allclose(joint.sum(axis=0),[f,q,q,q])
    p, output=admission(joint)
    return {"pass":p,"Bell_weights":output,"PPT_negativity":max(0.,max(output)-.5),
            "independent_two_copy_pass_and_F":independent_step(f)}


def run(cfg):
    data=read(cfg["source"])["fixed_protocol"]
    out={}
    for t in cfg["thermal_windows_K"]:
        model=data[t]
        a=model["sector_pass_singlet"]
        b=model["sector_pass_per_triplet"]
        f=a/(a+3*b)
        pmark=(a+3*b)/4
        da=cfg["conditional_rates_halfwidth"]
        source=cfg["source_trace_distance"]
        # Witness A-Q*M has spectral span at most one for a joint classical flag and Bell measurement.
        lower=(a-da-4*source)/(a-da+3*(b+da))
        probability_lower=pmark-da-source
        error=cfg["error_per_accepted_local_purification"]
        meter=cfg["readout_visibility_error"]
        out[t]={"single_F":f,"single_S":2*math.sqrt(2)*(4*f-1)/3,
                "certified_F_floor":lower, "pmark_lower":probability_lower,
                "ideal_route":route(f,pmark,0,0,0,cfg["stages_max"]),
                "tolerance_route":route(lower,probability_lower,error,meter,cfg["purification_yield_halfwidth"],cfg["stages_max"])}
        if f>.5:
            out[t]["correlated_copy_rival"]=correlate(f)
    return out


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if a is None:
        return b is None
    return math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    output=run(read("independent_inputs.json"))
    if parser.parse_args().check:
        assert close(output,read("independent_results.json"))
        print("3800 remote recurrence, CHSH bounds and identical one-copy correlated rival verified")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
