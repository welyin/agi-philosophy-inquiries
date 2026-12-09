"""Enumerate resolved energy paths and the null space of all forward source tags."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STATES = list(itertools.product(range(2), range(3), range(2)))


def contact(z, gate, probability):
    i,r,j = z
    if gate=="low" and (i,r) in ((1,0),(0,1)):
        alt = (1-i,1-r,j)
    elif gate=="high" and (r,j) in ((1,1),(2,0)):
        alt = (i,3-r,1-j)
    else:
        return [(z,1.)]
    return [(z,1-probability),(alt,probability)]


def conditional_kernel(pair, backwards):
    gates = list(zip(("low","high"), pair))
    if backwards:
        gates.reverse()
    result = np.zeros((12,9))
    for n,z in enumerate(STATES):
        reached = set()
        for middle,p1 in contact(z,*gates[0]):
            for final,p2 in contact(middle,*gates[1]):
                if p1*p2==0:
                    continue
                assert final not in reached
                reached.add(final)
                result[n, 3*(final[0]-z[0]+1)+final[2]-z[2]+1] += p1*p2
    assert np.allclose(result.sum(axis=1),1)
    return result


def table(y,p,kernel):
    weights = np.vstack(((1-p)*y[0],p*y[1])).reshape(-1)
    return (weights @ kernel).reshape(3,3)


def reconstruct(j,p,p0):
    # Split a whole column into its possible unnormalized initial/final bit pairs.
    same_one = p0*j.sum(axis=0)-j[2]
    parts = {(1,0):j[0],(0,1):j[2],(1,1):same_one,(0,0):j[1]-same_one}
    assert min(float(v.min()) for v in parts.values())>-1.e-13
    ratios = [(1-p)/(1-p0),p/p0]
    f = np.zeros_like(j)
    rev = np.zeros_like(j)
    for (i,ii),line in parts.items():
        f[ii-i+1] += ratios[i]*line
        rev[i-ii+1] += ratios[ii]*line[::-1]
    return f,rev


def run():
    p0,p,b = 1/3,.45,3.2
    weight = .5**(b/2)
    qr = np.array([1.,.5,.5*weight])
    qr /= qr.sum()
    qj = np.array([1., weight])/(1+weight)
    cond = np.broadcast_to(np.outer(qr,qj),(2,3,2)).copy()
    prior = json.loads((HERE/"results.json").read_bytes())
    checks = {}
    for name,pair in (("full_swaps",(1.,1.)),("partial",(.6,.7))):
        f = conditional_kernel(pair,False)
        r = conditional_kernel(pair,True)
        j = table(cond,p0,f)
        cal_err, entropy, both = 0.,0.,None
        for target in (0.,.10,p0,.45,.75,1.):
            ff,rr = reconstruct(j,target,p0)
            assert np.allclose(ff,table(cond,target,f)) and np.allclose(rr,table(cond,target,r))
            cal_err=max(cal_err,abs(ff-table(cond,target,f)).max(),abs(rr-table(cond,target,r)).max())
            if target!=p:
                continue
            reversed_events = rr[::-1,::-1]
            support = ff>0
            entropy = np.sum(ff[support]*np.log(ff[support]/reversed_events[support]))
            reverse_mask = rr>0
            reverse_entropy = np.sum(rr[reverse_mask]*np.log(rr[reverse_mask]/ff[::-1,::-1][reverse_mask]))
            assert abs(entropy-reverse_entropy)<1.e-12
            both = [ff[2,2],rr[2,2]]
        checks[name] = dict(max_abs_all_six_preparations=cal_err,
                            mean_log_odds_nats=entropy, double_absorption_F_R=both)
    assert np.allclose(checks["full_swaps"]["double_absorption_F_R"][1], prior["full_swaps"]["reverse"][2][2])

    # Per-i constraints: each 3-by-2 preparation has prescribed row and column marginals
    # and every forward ticket conditioned on i is observable.
    identity = np.eye(6).reshape(6,3,2)
    marginal_rows = np.vstack((identity.sum(axis=1).T,identity.sum(axis=2).T))
    forward = conditional_kernel((1.,1.),False)
    reverse = conditional_kernel((1.,1.),True)
    ranks=[]
    for i in range(2):
        matrix=np.vstack((marginal_rows,forward[6*i:6*(i+1)].T))
        ranks.append(int(np.linalg.matrix_rank(matrix)))
    direction = np.zeros_like(cond)
    direction[0,0] = [1.,-1.]
    direction[0,1] = [-1.,1.]
    assert ranks==[5,6] and np.allclose(direction[0].flatten() @ forward[:6],0)
    low = max(-cond[0,0,0],-cond[0,1,1])
    high = min(cond[0,0,1],cond[0,1,0])
    baseline = table(cond,p,reverse)
    slope = table(direction,p,reverse)
    assert np.allclose(slope[1,0],1-p) and np.allclose(slope[2,1],p-1)
    assert np.count_nonzero(abs(slope)>1.e-13)==2
    extreme = []
    for eta in (low,.08,high):
        changed = cond+eta*direction
        assert changed.min()>-1.e-14
        for i in range(2):
            assert np.allclose(changed[i].ravel()@forward[6*i:6*(i+1)],cond[i].ravel()@forward[6*i:6*(i+1)])
        rev = table(changed,p,reverse)
        assert np.allclose(rev,baseline+eta*slope)
        if eta==.08:
            assert np.allclose(rev,prior["full_swaps"]["correlated_counterexample"]["reverse"])
        extreme.append(dict(eta=eta, reverse_same_low_minus_high=rev[1,0],
                            reverse_plus_low_same_high=rev[2,1],
                            reverse_high_heat=b*(rev[:,2].sum()-rev[:,0].sum())))
    return dict(resolved_path_checks=checks, conditional_audit_matrix_ranks=ranks,
                forward_invisible_directions_per_initial_bit=[6-k for k in ranks],
                allowed_closed_eta_interval=[low,high], sharp_endpoints_and_main_example=extreme)


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2.e-11,abs_tol=1.e-14)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=run()
    target=HERE/"independent_results.json"
    if args.write:
        with target.open("x",encoding="utf8") as stream:
            stream.write(json.dumps(out,indent=2,allow_nan=False)+"\n")
    if args.check or not args.write:
        assert same(out,json.loads(target.read_bytes()))
    print("Allowed eta window:",out["allowed_closed_eta_interval"])
