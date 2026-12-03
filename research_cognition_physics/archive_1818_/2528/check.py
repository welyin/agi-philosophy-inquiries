"""Recompute loss-sensitive memory/Bell bounds from a published ion-node summary."""

import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def accepted_old_bell(s, f):
    # Bound the norm of three antipodal success-fidelity contrasts using only
    # the six-state arithmetic average. The Choi identity itself is exact.
    l1_bound = min(3, 6*f, 6*(1-f))
    full = math.floor(l1_bound)
    delta_norm = math.sqrt(full + (l1_bound-full)**2)
    base = (3*f-1)/2
    width = min(s,1-s)*delta_norm/(4*s)
    return base, max(0,base-width), min(1,base+width)


def joint_interval(a,b):
    return max(0,a+b-1), min(a,b)


def check_qubit_identity():
    # One actual non-TP diagonal survival filter K=diag(sqrt(.9),sqrt(.5)).
    # Z signs with unequal survival; a subsequent nonunital reset makes their
    # conditional fidelities different. Compare direct Kraus and six inputs.
    import cmath
    root = math.sqrt
    rho, x = .23, 1/root(2)
    kraus = [
        [[root((1-rho)*.9),0],[0,root((1-rho)*.5)]],
        [[root(rho*.9),0],[0,0]], [[0,root(rho*.5)],[0,0]],
    ]
    states = [(x,x),(x,-x),(x,1j*x),(x,-1j*x),(1,0),(0,1)]
    ss, fs = [], []
    for state in states:
        success, returned = 0., 0.
        for mat in kraus:
            out = [sum(a*b for a,b in zip(row,state)) for row in mat]
            success += sum(abs(z)**2 for z in out)
            returned += abs(sum(complex(a).conjugate()*b for a,b in zip(state,out)))**2
        ss.append(success)
        fs.append(returned/success)
    s = sum(ss)/6
    exact = sum(abs(mat[0][0]+mat[1][1])**2/4 for mat in kraus)/s
    weighted = (3*sum(a*b for a,b in zip(ss,fs))/(6*s)-1)/2
    assert abs(exact-weighted)<1e-12
    bad,lo,hi=accepted_old_bell(s,sum(fs)/6)
    assert lo<=exact<=hi and abs(bad-exact)>.001
    return {"exact_accepted_Bell":exact,"wrong_equal_survival_formula":bad}


def calculate(d):
    out={}
    for run in d["runs"]:
        s,f,b=run["memory_survival"],run["accepted_six_fidelity"],run["link_fidelity"]
        base,lo,hi=accepted_old_bell(s,f)
        joint_S=joint_interval(lo,b)[0],joint_interval(hi,b)[1]
        joint_H=joint_interval(s*lo,b)[0],joint_interval(s*hi,b)[1]
        # Physical survival uncertainty not supplied. For these measured ranges,
        # the lower memory bound increases with f; evaluate the low endpoint.
        f_low=f-run["memory_error"]
        lo_edge=accepted_old_bell(s,f_low)[1]
        assert all(accepted_old_bell(s,f_low+j*run["memory_error"]/50)[1]>=lo_edge-1e-14
                   for j in range(101))
        out[run["label"]]={
            "memory_conditioned_equal_acceptance_special_case":base,
            "memory_conditioned_any_qubit_acceptance_bound":[lo,hi],
            "old_Bell_and_survival_weight":[s*lo,s*hi],
            "memory_lower_at_printed_one_error_low_f_with_fixed_survival":lo_edge,
            "joint_Bell_conditional_on_same_S_if_link_conditioned_on_S":joint_S,
            "joint_Bell_and_S_if_link_conditioned_on_S":[s*p for p in joint_S],
            "joint_Bell_and_S_if_link_before_S":joint_H,
            "joint_conditional_lower_if_uniform_survival_and_link_after_S":max(0,b+base-1),
            "heldout_fixed_storage_survival_from_separate_lifetime":math.exp(-run["window_s"]/d["memory_lifetime_s"]),
        }
    tab=d["table_1_percent"]
    budget=[sum(tab[k][i] for k in tab if k not in ("length_order","total")) for i in range(3)]
    assert all(abs(x-y)<1e-12 for x,y in zip(budget,tab["total"]))
    rate=d["runs"][-1]["rate_per_s"]
    tau=d["memory_lifetime_s"]
    # Alternative random stopping contract; not the original 300 ms protocol.
    return {"runs":out,"qubit_example":check_qubit_identity(),"source_budget_sum_percent":budget,
            "counterfactual_exponential_first_hit":{
                "decay_survival_at_mean_wait":math.exp(-1/(rate*tau)),
                "mean_survival_at_random_hit":rate/(rate+1/tau),
                "hit_by_300ms":1-math.exp(-rate*.3),
                "hit_by_300ms_before_decay":rate/(rate+1/tau)*(1-math.exp(-(rate+1/tau)*.3))
            }}


def stable(x):
    if isinstance(x,dict): return {k:stable(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)): return [stable(v) for v in x]
    if isinstance(x,float): return round(x,10) or 0.0
    return x


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    d=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    raw=(json.dumps(stable(calculate(d)),indent=2,sort_keys=True)+"\n").encode("utf-8")
    path=HERE/"results.json"
    if args.check:
        if raw!=path.read_bytes(): raise SystemExit("stored results differ")
    else:
        path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
