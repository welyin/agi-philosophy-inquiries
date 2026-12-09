"""Equal-entropy Gibbs, frozen populations and a reusable finite auxiliary."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def probabilities(levels, beta):
    raw = np.exp(-beta*(levels-np.min(levels)))
    return raw/np.sum(raw)


def entropy(prob):
    return -float(prob @ np.log(prob))


def isoentropic(levels, target):
    lo, hi = 0., 1.
    while entropy(probabilities(levels,hi)) > target:
        hi *= 2
    for _ in range(70):
        mid = (lo+hi)/2
        if entropy(probabilities(levels,mid))>target:
            lo = mid
        else:
            hi = mid
    beta = (lo+hi)/2
    return beta, probabilities(levels,beta)


def second(func,delta=1e-3):
    return (func(delta) + func(-delta) - 2*func(0.))/delta**2


def run():
    beta = math.log(2)
    base = np.array([0.,1.,2.,3.])
    deriv = np.array([0.,1.,4.,5.])
    initial = probabilities(base,beta)
    target_entropy = entropy(initial)
    lam = 0.5
    levels = base+lam*deriv
    b1, final = isoentropic(levels,target_entropy)
    energy_gap = float((initial-final)@levels)
    relative = float(initial@np.log(initial/final))
    assert abs(relative/b1-energy_gap)<1e-13
    expected = -beta*16/97
    def gibbs_energy(l):
        energies = base+l*deriv
        return float(energies@isoentropic(energies,target_entropy)[1])
    curvature = second(gibbs_energy)
    assert abs(curvature-expected)<1e-6
    # A noncommuting, nondegenerate three-level example. V is positive.
    e = np.array([1.,2.,4.])
    v = np.array([[.4,.12,.05],[.12,.9,-.1],[.05,-.1,1.1]])
    assert np.min(np.linalg.eigvalsh(v))>0
    p = probabilities(e,beta)
    def branch(l,thermal):
        spectrum = np.linalg.eigvalsh(np.diag(e)+l*v)
        probs = isoentropic(spectrum,entropy(p))[1] if thermal else p
        return float(spectrum@probs)
    ad_hessian = sum(2*(p[i]-p[j])*v[i,j]**2/(e[i]-e[j])
                     for i in range(3) for j in range(i+1,3))
    diag_center = np.diag(v)-p@np.diag(v)
    en_center = e-p@e
    residual = diag_center-en_center*(p@(en_center*diag_center))/(p@(en_center**2))
    iso_hessian = ad_hessian-beta*(p@(residual**2))
    assert abs(second(lambda l:branch(l,False))-ad_hessian)<1e-6
    assert abs(second(lambda l:branch(l,True))-iso_hessian)<1e-6
    return dict(beta0=beta,lambda_final=lam,gain_A=1+lam,gain_B=1+2*lam,
                initial_populations=initial.tolist(),isoentropic_populations=final.tolist(),
                final_inverse_temperature=b1,entropy_nats=target_entropy,
                population_A_initial=float(initial[1]+initial[3]),population_A_target=float(final[1]+final[3]),
                population_B_initial=float(initial[2]+initial[3]),population_B_target=float(final[2]+final[3]),
                initial_purity=float(initial@initial),new_purity=float(final@final),
                min_trace_distance_from_unitary_orbit=float(np.sum(abs(initial-final))/2),
                minimum_unitary_energy_above_Gibbs=energy_gap,relative_entropy_over_beta=relative/b1,
                commuting_pair_exact_frozen_Hessian=0,commuting_pair_exact_Gibbs_Hessian=expected,
                commuting_pair_difference_check=curvature,
                noncommuting_three_level_frozen_Hessian=float(ad_hessian),
                noncommuting_three_level_Gibbs_Hessian=float(iso_hessian))


def agree(x,y,key=""):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(agree(v,y[k],k) for k,v in x.items())
    if isinstance(x,list):
        return len(x)==len(y) and all(agree(v,w,key) for v,w in zip(x,y))
    return math.isclose(x,y,rel_tol=2e-10,abs_tol=5e-9 if key.endswith("difference_check") else 1e-13)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run()
    if parser.parse_args().check:
        assert agree(result,json.loads((HERE/"independent_results.json").read_text(encoding="utf8")))
        print("3075 finite entropy, unitary orbit and noncommuting response checks passed")
    else:
        print(json.dumps(result,indent=2))
