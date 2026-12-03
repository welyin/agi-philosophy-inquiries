"""Use the physical KG outputs, two finite energy ladders and the old material boundary."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent


def same(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=3e-10)


def val(x):
    return round(float(np.real(x)),10) or 0.


def entropy(p):
    return -sum(x*math.log(x) for x in p if x>0)


def joint_gate(L,kappa,kx,delta):
    size=9*L
    coupling=np.zeros((size,size))
    def index(src,kg,w):
        return (3*src+kg)*L+w
    for leg in (1,2):
        lift=int(leg==1)
        for n in range(L-lift):
            i=index(leg,0,n)
            j=index(0,leg,n+lift)
            coupling[i,j]=coupling[j,i]=1
    h=(np.array([0,kappa,kappa])[:,None,None]+np.array([0,kx,kappa])[None,:,None]
       +delta*np.arange(L)[None,None,:]).ravel()
    same(h[:,None]*coupling,coupling*h[None,:])
    gate=np.eye(size)-1j*coupling-coupling@coupling
    same(gate.conj().T@gate,np.eye(size))
    return gate


def go():
    prior=runpy.run_path(str(STAGE/"1838"/"check.py"))
    src=runpy.run_path(str(STAGE/"1836"/"check.py"))
    gamma,live,original,h,t,_,_=src["prep"]()
    strain=json.loads((STAGE/"1837"/"inputs.json").read_bytes())
    q=strain["applied_fractional_strain"]
    same(strain["calibration_axis"], [1,0,0])
    kg=runpy.run_path(str(prior["HERE"]/prior["CFG"]["matter"]))
    mass2=np.linalg.eigvalsh(np.asarray(kg["MASS"],float))[0]
    kappa=2*math.sqrt(mass2+1)
    kx=2*math.sqrt(mass2+(1+q)**-2)
    delta=kappa-kx
    assert delta>0
    beta=math.log(gamma[0,0]/gamma[1,1])/kappa
    r=math.exp(-beta*delta)
    L=5
    w=r**np.arange(L)
    w/=sum(w)
    u,d=1-w[-1],1-w[0]
    same(d,r*u)
    shift=np.diag(np.ones(L-1),-1)
    g=joint_gate(L,kappa,kx,delta)
    thermal=np.exp(-beta*np.array([0,kx,kappa]))
    thermal/=thermal.sum()
    ref=np.kron(np.kron(gamma,np.diag(thermal)),np.diag(w))
    same(g@ref@g.conj().T,ref)
    rates=gamma[1,1]*u/(gamma[0,0]*d)
    same(rates,thermal[1]/thermal[0])
    sigma=np.diag([.25,.25]+[.1]*5)
    unitary=original["unitary"](h,2*t)
    before=(unitary@np.kron(live,sigma)@unitary.conj().T).reshape(3,7,3,7)
    six=np.trace(before[:,2:,:,2:],axis1=1,axis2=3)
    six[0,:]=six[:,0]=0
    trigger=six.trace().real
    same(trigger,2/9)
    hadamard=np.array([[1,1],[1,-1]])/math.sqrt(2)
    phase=np.diag([1,1j])
    injection=hadamard@phase@six[1:,1:]@phase.conj().T@hadamard/trigger
    same(np.diag(injection),[.5,.5])
    same(abs(injection[0,1]),.5)
    weight=np.diag(w)
    independent=np.kron(weight,weight).astype(complex)
    correlated=np.zeros_like(independent)
    for j in range(16):
        vec=np.sqrt(w)*np.exp(2j*math.pi*j*np.arange(L)/16)
        joint=np.kron(vec,vec)
        correlated+=np.outer(joint,joint.conj())/16
    same(correlated.diagonal(),independent.diagonal())
    same(np.trace(correlated.reshape(L,L,L,L),axis1=1,axis2=3),weight)
    energy=(np.arange(L)[:,None]+np.arange(L)[None,:]).ravel()
    same(energy[:,None]*correlated,correlated*energy[None,:])
    # In each total-energy sector move the old thermal multiplicity to a
    # five-state, degenerate clean memory. The inputs here have memory index 0.
    preparation=np.zeros((L*L,L,L*L),complex)
    sizes=[]
    for total in range(2*L-1):
        positions=np.flatnonzero(energy==total)
        sizes.append(len(positions))
        for record,old in enumerate(positions):
            preparation[positions,record,old]=1/math.sqrt(len(positions))
    iso=preparation.reshape(L**3,L**2)
    same(iso.conj().T@iso,np.eye(L**2))
    same((np.repeat(energy,L)[:,None]-energy[None,:])*iso,0)
    after=(iso@independent@iso.conj().T).reshape(L*L,L,L*L,L)
    same(np.trace(after,axis1=1,axis2=3),correlated)
    preparation_memory=max(sizes)
    flip=np.diag((-1.)**np.arange(L))
    neg=np.kron(flip,np.eye(L))
    travel=np.kron(shift,shift.T)
    ret=original["unitary"](h,t)
    rows={}
    for name,rho,op in (("independent_Gibbs",independent,travel),
                        ("common_phase",correlated,travel),
                        ("common_relative_pi",neg@correlated@neg,travel),
                        ("same_actual_ladder",weight,shift.T@shift)):
        same(np.trace(rho),1)
        success_x=np.trace(op@rho@op.conj().T).real
        cross=np.trace(op@rho)
        final=injection*np.array([[success_x,cross],[cross.conj(),1]])
        joint_success=final.trace().real
        native=phase.conj().T@hadamard@final@hadamard@phase/joint_success
        bright=np.sum(native).real/2
        ring=np.zeros((3,3),complex)
        ring[1:,1:]=native
        state=(ret@np.kron(ring,sigma)@ret.conj().T).reshape(3,7,3,7)
        sout=np.trace(state,axis1=0,axis2=2)
        p6=sout.diagonal()[2:].sum().real
        same(p6,.5+.25*(bright+math.sin(math.pi/(2*math.sqrt(2)))**2))
        same(cross,{"independent_Gibbs":0,"common_phase":u*d,
                    "common_relative_pi":-u*d,"same_actual_ladder":u}[name])
        rows[name]={"both_transfers_given_initial_trigger":val(joint_success),
                    "both_transfers_per_original_lambda_plus_trial":val(trigger*joint_success),
                    "return_signed_conditional":val(2*bright-1),
                    "six_leg_verification_given_both":val(p6),
                    "six_and_both_per_original_lambda_plus_trial":val(trigger*joint_success*p6)}
    sums=np.convolve(w,w)
    sizes=np.convolve(np.ones(L),np.ones(L))
    I=2*entropy(w)-entropy(sums)
    same(I,np.dot(sums,np.log(sizes)))
    obs_norm=np.linalg.norm((travel+travel.conj().T)/2,ord=2)
    same(obs_norm,math.cos(math.pi/(L+1)))
    lower=(u*d)**2/(2*obs_norm**2)
    return {"axis_strain":q,"gap":val(kappa),"x_pair_energy":val(kx),"work_rung_gap":val(delta),
            "ladder_levels":L,"gibbs_weights":list(map(val,w)),"forward_x":val(u),"reverse_x":val(d),
            "x_collision_up_down_ratio":val(rates),"y_collision_up_down_ratio":val(gamma[2,2]/gamma[0,0]),
            "actual_balanced_source_joint_flag":val(trigger),"return_cases":rows,
            "fresh_correlation_free_energy_over_kappa":val(I/(beta*kappa)),"correlation_nats":val(I),
            "measured_quadrature_operator_norm":val(obs_norm),"pinsker_at_maximal_signal_nats":val(lower),
            "degenerate_clean_preparation_memory_levels":preparation_memory}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    answer=go()
    out=HERE/"independent_results.json"
    if args.check:
        if answer!=json.loads(out.read_bytes()):
            raise ValueError("1853 independent result changed")
        print("1853 independent PASS",hashlib.sha256(out.read_bytes()).hexdigest()[:12])
    else:
        out.write_text(json.dumps(answer,indent=2)+"\n",encoding="utf8")
