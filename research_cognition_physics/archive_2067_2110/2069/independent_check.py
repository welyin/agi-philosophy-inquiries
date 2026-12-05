"""A material sign reference for a reflection-symmetric null-cut coherent channel."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from math import exp, log1p, pi, sqrt
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def exact_source():
    block=json.loads((HERE.parent/"../archive_2034_2066/2066/record_cost_results.json").read_bytes())
    row=[F(block["one_block_weight_before_recoil"][str(i)]) for i in (-1,0,1)]
    jump=[p/sum(row) for p in row]
    assert jump==[F(1680,63067),F(59707,63067),F(1680,63067)]
    weights=[1]
    for _ in range(64):
        result=[0]*(len(weights)+2)
        for j,w in enumerate(weights):
            for k,p in enumerate(jump):
                result[j+k]+=w*p.numerator
        weights=result
    assert weights==weights[::-1] and sum(weights)==63067**64
    normalizer=sum(weights)
    zero=F(weights[64],normalizer)
    one=F(2*weights[65],normalizer)
    variance=F(sum(w*(i-64)**2 for i,w in enumerate(weights)),normalizer)
    assert variance==128*jump[0]
    return zero,one,variance


def bernoulli_cost(distance):
    return distance*(log1p(distance)-log1p(-distance))


def slope(distance):
    return log1p(distance)-log1p(-distance)+2*distance/(1-distance**2)


def joint_bound(demand, signal_weight):
    # Convex scalar minimization over reference distance; prime diverges at endpoints.
    left,right=demand,1.0
    for _ in range(66):
        mid=(left+right)/2
        if mid==left or mid==right:
            break
        derivative=slope(mid)-signal_weight*demand/mid**2*slope(demand/mid)
        if derivative<0:
            left=mid
        else:
            right=mid
    v=(left+right)/2
    total=(bernoulli_cost(v)+signal_weight*bernoulli_cost(demand/v))/4
    return v,total


def check_binary_norm():
    # Two finite normal states with a parity that exchanges each plus/minus pair.
    parity=np.diag([1,-1])
    signal=np.array([[.71,.18j],[-.18j,.29]])
    ref=np.array([[.28,.19],[.19,.72]])
    dx=signal-parity@signal@parity
    dy=ref-parity@ref@parity
    even=lambda a:(a+np.kron(parity,parity)@a@np.kron(parity,parity))/2
    alternatives=even(np.kron(signal,ref))-even(np.kron(parity@signal@parity,ref))
    np.testing.assert_allclose(alternatives, np.kron(dx,dy)/2,atol=1e-14)
    norm=lambda a:np.abs(np.linalg.eigvalsh(a)).sum()/2
    assert abs(norm(alternatives)-norm(dx)*norm(dy))<1e-13


def check_even_meter():
    # Direct Gaussian quadrature, independent from the closed characteristic function.
    nodes,weights=np.polynomial.hermite.hermgauss(35)
    words={}
    for sign in (1,-1):
        x=sign*pi/2+sqrt(2)*nodes[:,None]
        y=pi/2+sqrt(2)*nodes[None,:]
        score=np.sum((weights[:,None]*weights[None,:])*(np.cos(x-y)-np.cos(x+y)))/(2*pi)
        assert abs(score-sign/exp(1))<2e-13
        words[str(sign)]=round(float(score),12)
    return {"variance_each":1,"absolute_mean_each_in_radians":round(pi/2,12),
            "signed_binary_readout":words,"equal_prior_success":round((1+exp(-1))/2,12)}


def calculate():
    check_binary_norm()
    zero,one,var=map(float,exact_source())
    nonzero=1-zero
    output={}
    for e in (.01,.000001):
        all_demand=1-2*e/nonzero
        one_demand=1-2*e/one
        v,answer=joint_bound(one_demand,var)
        output[str(e)]={
            "distance_required_of_fixed_reference_even_with_unlimited_signal":round(all_demand,12),
            "fixed_reference_modular_budget_alone_at_least":round(bernoulli_cost(all_demand)/4,10),
            "linear_count_code_demand_from_absC_1":round(one_demand,12),
            "linear_code_simple_total_bound":round((var+1)*bernoulli_cost(one_demand)/4,10),
            "linear_code_optimized_total_bound":round(answer,8),
            "reference_distance_at_minimum_of_converse":round(v,11),
        }
    return {"natural_zero_probability":round(zero,12),"probability_absC_1":round(one,12),
            "count_variance":round(var,12),"max_success_without_sign_even_if_magnitude_given":round((1+zero)/2,12),
            "necessary_modular_budgets_nats":output,"finite_local_even_meter":check_even_meter()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(calculate(),indent=2)+"\n").encode("utf-8")
    path=HERE/"independent_results.json"
    if args.check:
        if path.read_bytes()!=data:
            raise SystemExit("stored results differ")
    else:
        path.write_bytes(data)
    print("2069 finite sign reference",hashlib.sha256(data).hexdigest()[:12])
