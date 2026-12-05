"""Overlapping surveyed patches, finite swaps and conditional mutual information."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def marginal(state, keep):
    tensor = state.reshape((2,)*6)
    remaining = 3
    for idx in reversed(range(3)):
        if idx not in keep:
            tensor = np.trace(tensor, axis1=idx, axis2=idx+remaining)
            remaining -= 1
    return tensor.reshape(2**len(keep),-1)


def logm(state):
    eig, vectors = np.linalg.eigh(state)
    assert min(eig)>0
    return (vectors*np.log(eig)) @ vectors.conj().T


def trace_mean(state, operator):
    return float(np.trace(state @ operator).real)


def S(state):
    return -trace_mean(state, logm(state))


def cmi(state):
    return S(marginal(state,[0,1]))+S(marginal(state,[1,2]))-S(marginal(state,[1]))-S(state)


def reset(state,q):
    return (1-q)*state+q*np.kron(marginal(state,[0]),marginal(state,[1,2]))


def random_state(rng):
    X = rng.normal(size=(8,8))+1j*rng.normal(size=(8,8))
    X = X @ X.conj().T+np.eye(8)
    return X/np.trace(X)


def main():
    params=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    p=np.array(params["one_bit_populations"])
    q=params["reset_probability"]
    words=np.array(list(product((0,1),repeat=3)))
    product_weights=np.prod(np.where(words,p,1-p),axis=1)
    weights=product_weights+params["parity_contrast"]*(-1.)**words.sum(axis=1)/8
    tau=np.diag(weights)
    rho=reset(tau,q)
    for keep in ([0,1],[1,2],[1],[0,2]):
        assert np.allclose(marginal(rho,keep),marginal(tau,keep))
    H=np.diag(-np.log(weights))
    areas=np.diag(words @ np.log((1-p)/p))
    dS=S(rho)-S(tau)
    qheat=trace_mean(rho-tau,H)
    dA=trace_mean(rho-tau,areas)
    dI=cmi(tau)-cmi(rho)
    assert np.isclose(dS,dI) and qheat>=dS>=q*cmi(tau)>0 and abs(dA)<1e-12

    # A and C share a mediator B with nonuniform, independent conditional states.
    P = [(.8 if a==b else .2)*(.6 if b else .4)*(.7 if c==b else .3) for a,b,c in words]
    markov=np.diag(P)
    assert abs(cmi(markov))<1e-12
    rng=np.random.default_rng(params["seed"])
    smallest_excess=1.
    largest_markov_ratio=0.
    for _ in range(params["random_checks"]):
        trial=random_state(rng)
        out=reset(trial,q)
        slack=(1-q)*cmi(trial)-cmi(out)
        smallest_excess=min(smallest_excess,slack)
        rel=trace_mean(trial,logm(trial)-logm(markov))
        ratio=cmi(trial)/rel
        largest_markov_ratio=max(largest_markov_ratio,ratio)
        assert slack>=-1e-11 and -1e-10<=ratio<=1+1e-10
    return {"round":2747, "q":q, "three_cell_reference_CMI":round(cmi(tau),10),
            "after_exchange_CMI":round(cmi(rho),10), "guaranteed_gluing_error":round(q*cmi(tau),10),
            "observed_gluing_error":round(dI,10), "whole_boundary_entropy_change":round(dS,10),
            "full_interaction_energy_delivered":round(qheat,10), "surveyed_area_change":round(dA+0.,10),
            "largest_markov_CMI_to_D_ratio":round(largest_markov_ratio,9),
            "smallest_random_contraction_slack":round(smallest_excess,9)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(main(),indent=2,ensure_ascii=False)+"\n").encode()
    target=HERE/"results.json"
    if args.check:
        assert target.read_bytes()==payload
    else:
        target.write_bytes(payload)
    print("2747 main",hashlib.sha256(payload).hexdigest()[:12])
