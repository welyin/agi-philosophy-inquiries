import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def ghz(coherence):
    state = np.zeros((8, 8), complex)
    state[0, 0] = state[-1, -1] = .5
    state[-1, 0] = coherence / 2
    state[0, -1] = coherence.conjugate() / 2
    return state


def paired_order(rho):
    # Put the two copies of each real participant next to each other.
    axes = (0, 3, 1, 4, 2, 5)
    return rho.reshape((2,) * 12).transpose(axes + tuple(a+6 for a in axes)).reshape(64, 64)


def observable():
    x = np.zeros((4, 4), complex)
    y = x.copy()
    x[1, 2], x[2, 1] = 1, 1
    y[1, 2], y[2, 1] = -1j, 1j
    op = np.zeros((64,64),complex)
    for sign, p, a, b in ((1,x,x,x),(-1,x,y,y),(-1,y,x,y),(-1,y,y,x)):
        op += sign * np.kron(p, np.kron(a,b)) / 4
    return op


def run(d):
    op = observable()
    def score(joint):
        return float(np.trace(op @ paired_order(joint)).real)
    rng = np.random.default_rng(3783)
    worst = 0.
    for _ in range(16):
        h = rng.normal(size=(8,3)) + 1j*rng.normal(size=(8,3))
        rho = h @ h.conj().T
        rho /= np.trace(rho)
        worst = max(worst, abs(score(np.kron(rho,rho))-2*abs(rho[-1,0])**2))
    e = d["statistical_score_halfwidth"] + 2*d["two_copy_product_trace_distance"] + d["readout_bias_bound"]
    rows = []
    for c in d["single_endpoint_coherence"]:
        rho = ghz(c*np.exp(.73j))
        s = score(np.kron(rho,rho))
        rows.append(dict(single_modulus=c, score=s, design_interval=[s-e,s+e]))
    p, m = ghz(1), ghz(-1)
    shared = score((np.kron(p,p)+np.kron(m,m))/2)
    independent = score(np.kron((p+m)/2,(p+m)/2))
    n = math.ceil(2*math.log(2/d["failure_per_stage"])/d["statistical_score_halfwidth"]**2)
    flag = (d["per_source_real_split_lower"] * d["herald_efficiency_lower"])**2
    # Chernoff lower-tail bound for the number of doubly heralded starts.
    log = math.log(1/d["failure_per_stage"])
    cap = math.ceil((n+log+math.sqrt(log**2+2*n*log))/flag)
    return dict(conditional_cases=rows, max_matrix_check_error=worst,
                witness_threshold_score=.25, common_phase_score=shared,
                fresh_independent_random_phase_score=independent, available_pairs=n,
                simultaneous_source_pair_attempt_cap=cap, actual_hardware=False)


def stable(v):
    if isinstance(v, dict):return {k:stable(w) for k,w in v.items()}
    if isinstance(v, list):return [stable(w) for w in v]
    if isinstance(v,float):return 0. if abs(v)<1e-12 else float(format(v,'.10g'))
    return v


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    out=stable(run(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))))
    p=HERE/"independent_results.json"
    if args.check:
        assert out==json.loads(p.read_text(encoding="utf8"))
        print("3783 independent terminal two-copy readout, reference memory and source budget verified")
    else:
        p.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
