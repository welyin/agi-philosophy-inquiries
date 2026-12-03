"""Same-run scopes of the 2019 Rydberg gate: coincidence witness and coarse failure instruments."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def simple(x):
    return float(f"{float(x):.10g}")


def late_targets():
    fidelity=F(81,100)
    gate_eff=F(417,1000)
    lower=2*fidelity-1
    # Target reference is indexed first in its +/- basis, then old reference,C,T.
    zero,one=np.eye(2)
    plus=(zero+one)/np.sqrt(2)
    minus=(zero-one)/np.sqrt(2)
    def ghz(t0,t1):
        return (np.kron(np.kron(zero,zero),t0)+np.kron(np.kron(one,one),t1))/np.sqrt(2)
    ghz0,ghz1=ghz(plus,minus),ghz(minus,plus)
    other=(np.kron(np.kron(zero,one),plus)+np.kron(np.kron(one,zero),minus))/np.sqrt(2)
    x,y,z=np.kron(zero,ghz0),np.kron(one,ghz1),np.kron(zero,other)
    ideal=(x+y)/np.sqrt(2)
    def check(a,b):
        coherent=np.sqrt(float(a))*x+np.sqrt(float(b))*y
        choi=np.outer(coherent,coherent)+float(1-a-b)*np.outer(z,z)
        assert np.isclose(ideal@choi@ideal,float(fidelity))
        marg=np.trace(choi.reshape(4,4,4,4),axis1=1,axis2=3)
        assert np.linalg.eigvalsh(4*float(gate_eff)*marg).max()<=1+1e-13
        first=choi[:8,:8]
        weight=np.trace(first)
        return (ghz0@first@ghz0)/weight,(ghz0@first@ghz0)-weight/2
    w=lower/(1+lower)
    assert np.isclose(check(w*lower,1-w)[0],float(lower))
    a,b=2*fidelity/9,8*fidelity/9
    net=2*fidelity/3-F(1,2)
    assert np.isclose(check(a,b)[1],float(net))
    return {"normalized_Choi_central":simple(fidelity),
            "each_late_target_conditional_GHZ_lower":simple(lower),
            "transmission_weighted_GHZ_lower":simple(fidelity),
            "each_target_net_GHZ_witness_per_impinging_pair_lower":simple(2*gate_eff*net),
            "tight_postselected_examples_checked":2}


def evidence():
    # Source: Tiarks et al., Nat Phys 15,124 (2019), main Fig 3 and author Appendix A5.
    fidelity=F(637,1000)
    width=F(45,1000)
    control=np.array([0.10,0.03])
    target=np.array([0.77,0.15])
    diag=np.kron(control,target)
    typical_shot=1.3e-5
    psi=np.array([1,0,0,1])/np.sqrt(2)  # local bases bring authors' state to Phi+.
    target_bell=np.outer(psi,psi)
    rho=float(fidelity)*target_bell+float((1-fidelity)/3)*(np.eye(4)-target_bell)
    partial=rho.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
    negativity=-np.minimum(np.linalg.eigvalsh(partial),0).sum()
    assert np.isclose(negativity,float(fidelity-F(1,2)))
    # Both effects have the four stated diagonal transmission probabilities.
    effects=[np.diag(diag),np.outer(np.sqrt(diag),np.sqrt(diag))]
    coherent_returns=[]
    for effect in effects:
        vals,vec=np.linalg.eigh(np.eye(4)-effect)
        W=(vec*np.sqrt(vals))@vec.T
        c=vals.min()
        inverse=np.sqrt(c)*np.linalg.inv(W)
        assert np.allclose(W@W,np.eye(4)-effect)
        assert np.linalg.norm(inverse,2)<=1+1e-13
        assert np.allclose(inverse@W,np.sqrt(c)*np.eye(4))
        coherent_returns.append(simple(c))
    return {"conditional_fidelity_estimator":simple(fidelity),"reported_error":simple(width),
            "conditional_negativity_lower_at_central_and_one_error_down":[simple(fidelity-F(1,2)),simple(fidelity-width-F(1,2))],
            "minimum_residual_fraction_if_other_successes_separable":simple(2*fidelity-1),
            "rough_component_model_RR_RL_LR_LL":list(map(simple,diag)),
            "uniform_circular_pair_mean_transmission":simple(np.mean(diag)),
            "uniform_original_partner_success_via_two_transmitted_ports_at_most":simple(min(diag)),
            "coherent_failure_port_uniform_recovery_for_diagonal_and_rank_one_effects":coherent_returns,
            "typical_coincidences_per_minute_from_published_cycle":simple(typical_shot*1e4*60/18),
            "conditional_negativity_times_typical_shot_only_if_same_ensemble":simple(negativity*typical_shot),
            "separate_2022_input_reference_and_late_target":late_targets()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evidence(),indent=2)+"\n").encode()
    dst=HERE/"independent_results.json"
    if args.check:
        if dst.read_bytes()!=raw:
            raise SystemExit("2363 independent mismatch")
    else:
        with dst.open("xb") as f:
            f.write(raw)
    print("2363 independent",hashlib.sha256(raw).hexdigest()[:12])
