"""Product six-state tests of a correlated and trace-decreasing two-way channel."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0,1],[1,0]])
Y = np.array([[0,-1j],[1j,0]])
Z = np.diag([1,-1])
PAULIS = (I,X,Y,Z)
STATES = [(I+s*P)/2 for P in (Z,X,Y) for s in (1,-1)]


def study(kraus):
    scores = []
    for a in STATES:
        for b in STATES:
            inp = np.kron(a,b)
            out = sum(matrix@inp@matrix.conj().T for matrix in kraus)
            scores.append([np.trace(out).real, np.trace(np.kron(a,I)@out).real,
                np.trace(np.kron(I,b)@out).real, np.trace(inp@out).real])
    p,ra,rb,both=np.mean(scores,axis=0)
    choi = sum(abs(np.trace(matrix))**2 for matrix in kraus)/16
    witness = (9*both-3*ra-3*rb+p)/4
    assert math.isclose(witness,choi,abs_tol=2e-14)
    return {"p":p, "all_input_RA":ra, "all_input_RB":rb,
            "all_input_Rboth":both,"success_conditioned_local_A":ra/p,
            "success_conditioned_local_B":rb/p,"all_input_partner_acceptance":choi,
            "conditional_joint_partner_fidelity":choi/p}


def pauli_instrument(fa,fb,joint):
    ops = []
    for i,op_a in enumerate(PAULIS):
        for j,op_b in enumerate(PAULIS):
            if i==0 and j==0:
                p=joint
            elif i==0:
                p=(fa-joint)/3
            elif j==0:
                p=(fb-joint)/3
            else:
                p=(1-fa-fb+joint)/9
            assert p>=-1e-12
            if p>1e-14:
                ops.append(np.sqrt(p)*np.kron(op_a,op_b))
    return ops


def run(cfg):
    ma,ma_err=cfg["fixed_photon_input_AP_Fig2b"]
    mb,mb_err=cfg["fixed_atom_input_PA_inferred_Fig4b"]
    fa,fb=(3*ma-1)/2,(3*mb-1)/2
    both_min=max(0.0,fa+fb-1)
    both_max=min(fa,fb)
    models={}
    for name,fe in [("anticorrelated_errors",both_min),("nested_errors",both_max)]:
        result=study(pauli_instrument(fa,fb,fe))
        assert np.allclose([result["p"],result["success_conditioned_local_A"],
                            result["success_conditioned_local_B"],result["conditional_joint_partner_fidelity"]],
                           [1,ma,mb,fe])
        models[name]=result
    # With the physical outputs relabelled after SWAP, CZ is identical to ideal
    # on both full one-sided calibration strips, yet has process fidelity 1/4.
    cz=np.diag([1,1,1,-1])
    for rho in STATES:
        for prod in (np.kron(rho,STATES[0]),np.kron(STATES[0],rho)):
            assert np.allclose(cz@prod@cz,prod)
    cq=[]
    e=np.diag(cfg["success_example_eigenvalues"])
    for rho in STATES:
        s=np.trace(e@rho).real
        cq.append((s,np.trace(STATES[1]@rho).real))
    denom=sum(s for s,f in cq)
    filter_kraus=[np.kron(np.diag(np.sqrt(np.diag(e))),I)@cz]
    return {"illustrative_marginal_choi_fidelities":[fa,fb],
        "sharp_models_if_common_marginals_were_available":models,
        "conditional_double_correct_threshold_for_joint_fidelity_over_half":(1+3*(ma+mb))/9,
        "threshold_using_upper_reported_local_errors_as_ranges":(1+3*(ma+ma_err+mb+mb_err))/9,
        "ideal_CZ_on_two_fixed_strips":study([cz]),
        "state_dependent_filter_joint_example":study(filter_kraus),
        "single_port_loss_bias_example":{"average_success":denom/6,
            "unweighted_conditional_fidelity":sum(f for s,f in cq)/6,
            "success_weighted_fidelity":sum(s*f for s,f in cq)/denom}}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-11)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    opt=p.parse_args()
    out=run(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8")))
    file=HERE/"independent_results.json"
    if opt.check:
        assert same(out,json.loads(file.read_text(encoding="utf-8")))
        print("3864 independent: 36 product inputs, correlated errors, original partners and nonuniform herald verified.")
    else:
        file.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
