"""Trace a possibly disturbed inventory and read a Fourier moment on two finite rulers."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))
I=np.eye(2,dtype=complex)
X=np.array([[0,1],[1,0]],complex)
Y=np.array([[0,-1j],[1j,0]],complex)
Z=np.diag([1.,-1.])


def channel_controlled_state(kraus,pump):
    """Return the two independent |+> path outputs, retaining an arbitrary old pump partner."""
    n=P["slots"]
    configurations=list(itertools.product([0,1],repeat=n))
    na=np.array([conf.count(0) for conf in configurations])
    counts=[na,n-na]
    chi=np.pi/2
    rho=np.zeros((4,4),complex)
    for op in kraus:
        lifted=np.kron(op,np.eye(2**(n-1)))
        paths=[]
        for first in counts:
            first_state=np.exp(1j*chi*first)[:,None]*pump
            routed=lifted@first_state
            for second in counts:
                paths.append((np.exp(1j*chi*second)[:,None]*routed/2).reshape(-1))
        paths=np.asarray(paths)
        rho+=paths@paths.conj().T
    assert abs(np.trace(rho)-1)<1e-12
    return rho


def pixels(n,M):
    assert M>4*n
    theta=2*np.pi*(np.arange(M)+.5)/M
    contrast=np.sinc(2*n/M)
    povm=[]
    for angle in theta:
        off=contrast*np.exp(-2j*n*angle)
        povm.append(np.array([[1,off],[np.conj(off),1]])/M)
    assert np.max(abs(sum(povm)-I))<1e-12
    return theta,povm,contrast


def spatial_score(rho):
    first,second=[pixels(n,m) for n,m in zip(P["harmonics"],P["bins"])]
    probabilities=np.array([[np.trace(rho@np.kron(a,b)).real for b in second[1]] for a in first[1]])
    assert min(probabilities.ravel())>=-1e-14 and abs(sum(probabilities.ravel())-1)<1e-12
    n,m=P["harmonics"]
    weights=np.cos(2*n*first[0][:,None]-2*m*second[0][None,:])
    return float(np.sum(weights*probabilities)),first[2]*second[2]/4


def direct_routed_kernel(kraus,input_qubit):
    E=(I+1j*Z)/np.sqrt(2)
    adj_z=sum(k.conj().T@Z@k for k in kraus)
    return np.trace(input_qubit@E@(-1j*adj_z)@E)


def run():
    pA=P["rail_A"]
    basis=list(itertools.product([0,1],repeat=P["slots"]))
    weights=np.array([pA**b.count(0)*(1-pA)**b.count(1) for b in basis])
    # Two preparations: completely orthogonal old address records, and a phase-biased slot.
    purification=np.diag(np.sqrt(weights)).astype(complex)
    slot=np.array([np.sqrt(pA),1j*np.sqrt(1-pA)])
    other=np.array([np.sqrt(pA),np.sqrt(1-pA)])
    ket=slot
    for _ in range(P["slots"]-1):
        ket=np.kron(ket,other)
    coherent=ket[:,None]
    p,q=P["p_A_to_B"],P["p_B_to_A"]
    classical=[np.sqrt(1-p)*np.outer(I[:,0],I[:,0]),np.sqrt(p)*np.outer(I[:,1],I[:,0]),
               np.sqrt(q)*np.outer(I[:,0],I[:,1]),np.sqrt(1-q)*np.outer(I[:,1],I[:,1])]
    beta=np.pi-.34
    rotation=np.cos(beta/2)*I-1j*np.sin(beta/2)*X
    result={}
    gram=0.
    for name,ops,expected in [("unchanged",[I],1),("exact_swap",[X],-1),
                              ("imperfect_measured",classical,1-2*(p*pA+q*(1-pA))),
                              ("coherent_rotation",[rotation],np.cos(beta))]:
        assert np.max(abs(sum(op.conj().T@op for op in ops)-I))<1e-12
        scores=[]
        kernels=[]
        for state,slot_density in [(purification,np.diag([pA,1-pA])),(coherent,np.outer(slot,slot.conj()))]:
            rho=channel_controlled_state(ops,state)
            kernel=direct_routed_kernel(ops,slot_density)
            score,gram=spatial_score(rho)
            assert np.isclose(score,gram*expected) and np.isclose(kernel.real,expected)
            assert abs(4*rho[1,2]-kernel)<1e-12
            scores.append(score)
            kernels.append(float(kernel.imag))
        result[name]={"true_exchange_real":float(expected),"pixel_scores":scores,"imaginary_parts":kernels}
    error=P["coverage_miss"]+2*P["label_error_probability"]+P["phase_registration_score"]
    error+=P["contact_and_loading_score"]+P["sampling_score"]
    cut=1-2*P["flip_lower_bound"]
    shared_interval=[-gram-error,gram*cut+error]
    isolated_interval=[gram-error,gram+error]
    assert shared_interval[1]<isolated_interval[0]
    prob=4*np.exp(-P["shots_in_each_ensemble"]*P["sampling_score"]**2/2)
    assert prob<0.001
    # A Fresnel/shear or unsupported high harmonic cannot be divided out by pixel inversion.
    assert abs(np.sinc(2*6/12))<1e-15
    return {"round":2644,"coordinate_multiplier":gram,"scenarios":result,
            "total_score_budget":error,"shared_update_allowed_scores":shared_interval,
            "isolated_copy_allowed_scores":isolated_interval,
            "two_ensemble_sampling_failure_at_most":float(prob),
            "orthogonal_or_coherent_partner_tests":2}


def tidy(obj):
    if isinstance(obj,dict): return {k:tidy(v) for k,v in obj.items()}
    if isinstance(obj,list): return [tidy(v) for v in obj]
    if isinstance(obj,(float,np.floating)): return round(float(obj),10)
    return obj


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=tidy(run())
    path=HERE/"results.json"
    if args.check:
        assert result==json.loads(path.read_text(encoding="utf-8-sig"))
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])


if __name__=="__main__":
    main()