"""Compare the exact finite-cell heat histogram against time-reversed histories."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def calculate():
    spec=read(HERE/"independent_inputs.json")
    cfg=read(HERE/spec["thermal"])
    q=cfg["equilibrium_occupation"]
    qc,qh=cfg["cold_and_hot_occupation"]
    a=cfg["per_slot_enable_probability"]
    n=spec["bits_per_port"]
    steps=spec["ticks"]
    states=list(itertools.product((0,1),repeat=2*n+1))
    index={s:i for i,s in enumerate(states)}
    trans=np.eye(len(states))*(1-a)
    for i,s in enumerate(states):
        for j in range(1,2*n+1):
            after=list(s)
            after[0],after[j]=after[j],after[0]
            trans[i,index[tuple(after)]]+=a/(2*n)
    assert np.allclose(trans,trans.T)
    assert np.allclose(trans.sum(axis=1),1)
    kernel=np.linalg.matrix_power(trans,steps)
    def prob(x,r):
        return r if x else 1-r
    def histogram(correlated=False):
        def bank(s,r):
            if correlated:
                return (prob(s[0],r) if len(set(s))==1 else 0.)
            return math.prod(prob(x,r) for x in s)
        bins={i:0. for i in range(-n,n+1)}
        for i,s in enumerate(states):
            init=prob(s[0],q)*bank(s[1:1+n],qc)*bank(s[1+n:],qh)
            for j,t in enumerate(states):
                if s[0]!=t[0]: continue
                delta=sum(t[1:1+n])-sum(s[1:1+n])
                bins[delta]+=init*kernel[i,j]
                if kernel[i,j]>0: assert sum(t)==sum(s)
        return bins
    def odds(r,l): return (r/(1-r))/(l/(1-l))
    factor=odds(qh,qc)
    standard=histogram()
    corr=histogram(True)
    for k in range(1,n+1):
        assert abs(standard[k]/standard[-k]-factor**k)<1e-10
    assert abs(corr[2]/corr[-2]-factor)<1e-10
    # A calibrated OR (one coin for both cells) has the same individual q
    # but lacks independent occupancies. Two quanta reads out that difference.
    # Compare raw positive vs negative counts; no division of noisy rare counts.
    eps=spec["incoming_occupation_error"]
    ep=spec["common_occupation_error"]
    dlo,dhi=qh-eps,qh+eps
    # q_L=2*q-q_R, hence the extremes are attained at opposite corners.
    flo,fhi=odds(dlo,2*(q+ep)-dlo),odds(dhi,2*(q-ep)-dhi)
    assert flo>1 and flo**2>fhi
    witness=lambda hist,f: hist[2]-f*hist[-2]
    cutoff=(flo**2+fhi)/2
    bound=spec["false_event_prob_budget_per_signed_bin"]*(1+cutoff)
    assert witness(standard,cutoff)>bound and witness(corr,cutoff)<-bound
    return {"q_right_over_left_odds_factor":round(factor,8),
            "two_quanta_factor_independent_cells":round(factor**2,8),
            "unconditional_probabilities_equal_work_endpoints":{kind:{str(k):round(v,9) for k,v in h.items()} for kind,h in (("product",standard),("paired",corr))},
            "two_quanta_factor_paired_cells":round(corr[2]/corr[-2],8),
            "one_quanta_factor_paired_cells":round(corr[1]/corr[-1],8),
            "calibrated_two_quantum_factor_ranges":{"product":[round(flo**2,7),round(fhi**2,7)],"paired":[round(flo,7),round(fhi,7)]},
            "common_threshold_factor":round(cutoff,7),
            "positive_minus_scaled_negative_witness":[round(witness(h,cutoff),9) for h in (standard,corr)],
            "per_model_witness_error_allowed_by_bin_bias":round(bound,9)}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    path=HERE/"independent_results.json"
    if args.check:
        assert read(path)==result
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result))
