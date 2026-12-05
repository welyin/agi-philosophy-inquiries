"""Conditional quantum soft readout with an explicit finite click transducer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
K=np.array([1.,0,0,1])
POL=np.array([0.,1,1j,0])/np.sqrt(2)
METRIC=np.array([1.,-1,-1,-1])


def dot(a,b):
    return (a*METRIC)@b


def storage(axis,gs,z):
    moment=.7*axis
    total=0j
    for mass,vec,g in zip([1.,1.4], [moment,-moment], gs):
        p=np.r_[np.sqrt(mass**2+moment@moment),vec]
        total+=g*dot(p,POL+z*K)**2/dot(p,K)
    return total


def rate(matrix,rho,effect):
    return float(np.trace(effect@matrix@rho@matrix.conj().T).real)


def mat_exp(generator,factor):
    vals,vec=np.linalg.eigh(generator)
    return (vec*np.exp(1j*factor*vals))@vec.conj().T


def finite_click(u,d,lam):
    # Two visits to the SAME detector, with hard unitary in between.
    zeros=np.zeros_like(d)
    kernel=np.block([[zeros,d.conj().T],[d,zeros]])
    n=len(d)
    joint=mat_exp(kernel,-lam)@np.kron(np.eye(2),u)@mat_exp(kernel,lam)
    return 1j*joint[n:,:n]/lam


def evaluate():
    h=.19
    z_grid=[0.,h,-h,2*h,-2*h]
    u=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
    plus=np.array([1.,1.])/np.sqrt(2)
    filt=np.outer(plus,plus)
    axes=np.eye(3)[:2]
    blind,inclusive=[],[]
    worst_ratio=0.
    for z in z_grid:
        diag=np.diag([storage(axis,[1.,1.8],z) for axis in axes])
        outgoing,incoming=diag@u,u@diag
        soft=outgoing-incoming
        blind.append(rate(soft,filt,filt))
        inclusive.append(rate(soft,np.eye(2)/2,np.eye(2)))
        exact=finite_click(u,diag,.04)
        bound=(np.sinh(.04*2*np.linalg.norm(diag,2))-.04*2*np.linalg.norm(diag,2))/.04
        worst_ratio=max(worst_ratio,np.linalg.norm(exact-soft,2)/bound)
        # Record of which visit: same accepted hard state, reservoir states orthogonal.
        if z==0:
            incoherent=rate(outgoing,filt,filt)+rate(incoming,filt,filt)
            overlap=np.trace(filt@outgoing@filt@incoming.conj().T)
            assert abs(incoherent-2*overlap.real)<1e-12
    assert np.max(np.abs(blind))<1e-12 and np.ptp(inclusive)>1e-3
    assert abs(rate(u,filt,filt)-.5)<1e-12 and incoherent>1e-3
    assert worst_ratio<=1
    eye=np.eye(2)
    projs=[np.diag(a) for a in eye]
    locked=sum(np.kron(p.T,p)/2 for p in projs)
    crossed=sum(np.kron(i.T,o)/4 for i in projs for o in projs)
    assert np.linalg.matrix_rank(locked)==2 and np.min(np.linalg.eigvalsh(crossed))==.25
    rng=np.random.default_rng(2755)
    # A general recoil has both transverse and longitudinal pieces.
    axes3=np.array([[1.,0,0],[.3,.4,np.sqrt(.75)],[0,1,0.]])
    n=3
    for _ in range(64):
        hard,_=np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))
        tests=[]
        inputs=[]
        for item in range(4):
            v=rng.normal(size=n)+1j*rng.normal(size=n)
            w=rng.normal(size=n)+1j*rng.normal(size=n)
            rho=np.outer(v,v.conj())/(v.conj()@v)
            effect=np.outer(w,w.conj())/(w.conj()@w)
            inputs.append((rho,effect))
        for z in z_grid:
            d=np.diag([storage(axis,[1.2,2.2],z) for axis in axes3])
            impulse=d@hard-hard@d
            tests.append(impulse)
        b=(tests[1]+tests[2]-2*tests[0])/(2*h*h)
        frame=sum(np.kron(rho.T,effect)/4 for rho,effect in inputs)
        vec=b.flatten(order="F")
        prediction=float(np.vdot(vec,frame@vec).real)
        intens=[sum(rate(t,r,e)/4 for r,e in inputs) for t in tests]
        d1=(intens[1]+intens[2])/2-intens[0]
        d2=(intens[3]+intens[4])/2-intens[0]
        assert abs(d2-4*d1-12*h**4*prediction)<1e-11
    return {"round":2755,"hard_acceptance_probability":.5,"filtered_soft_click_at_all_five":np.round(blind,9).tolist(),
            "inclusive_rhos_two_equal_weights_soft_rates":np.round(inclusive,8).tolist(),
            "orthogonal_which_visit_labels_filtered_rate_at_zero":round(incoherent,8),
            "finite_click_error_over_odd_Dyson_bound_max":round(worst_ratio,7),
            "paired_axis_test_operator_rank":2,"all_axis_pairs_operator_frame_floor":.25,
            "complex_three_channel_four_filter_ensembles":64}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evaluate(),indent=2)+"\n").encode()
    out=HERE/"independent_results.json"
    if args.check:
        assert out.read_bytes()==raw
    else:
        out.write_bytes(raw)
    print("2755 independent verified",hashlib.sha256(raw).hexdigest()[:12])
