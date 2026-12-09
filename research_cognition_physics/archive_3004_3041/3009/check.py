"""Autonomous conditional translation, a positive finite clock, and an all-input bound."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE=Path(__file__).resolve().parent


def cpair(z):
    return [float(z.real),float(z.imag)]


def tail_bound(z, distance):
    # Once the first missing power is reached the ratio of successive terms
    # is bounded by z/(d+1). Here d>z on every registered device.
    assert z/(distance+1)<1
    return z**distance/math.factorial(distance)/(1-z/(distance+1))


def ideal(T, gap, f0, a, v, nq):
    y=2*np.pi*np.arange(nq)/nq
    w=(1+np.cos(y))**2/(1.5*nq)
    tau=f0*T+a/v*(np.sin(y+v*T)-np.sin(y))
    coh=np.dot(w,np.exp(-1j*gap*tau))
    kick=gap*a/v*(2/3)*(1-np.cos(v*T))
    return coh,float(kick)


def numerical(K, g, f0, a, v, T, inputs):
    momenta=np.arange(-K,K+1,dtype=float)
    generator=np.diag(v*(K+momenta)+f0*g)
    generator+=np.diag(np.full(2*K,a*g/2),1)+np.diag(np.full(2*K,a*g/2),-1)
    en,basis=np.linalg.eigh(generator)
    assert en[0] > -1e-12
    initial=np.zeros(2*K+1)
    initial[K-1:K+2]=inputs
    evolved=(basis*np.exp(-1j*(en-v*K)*T)) @ (basis.T @ initial)
    ref=np.exp(-1j*momenta*v*T)*initial
    coh=np.vdot(ref,evolved)
    kick=np.dot(momenta,np.abs(evolved)**2)-np.dot(momenta,initial**2)
    interaction_expect=lambda state: f0*g+g*a*np.vdot(state[1:],state[:-1]).real
    balance=v*kick+interaction_expect(evolved)-interaction_expect(initial)
    assert abs(balance)<8e-12
    return coh,float(kick),float(en.min()),float(balance)


def compute(cfg):
    old=json.loads((HERE/cfg["old_clocks"]).read_bytes())
    gaps=sorted({float(x+y) for x in old["three_spin_excitations"] for y in (0.,old["dimer_gap"])})
    max_energy=max(gaps)
    v=cfg["velocity"]
    f0=cfg["mean_profile"]
    L=cfg["ring_length"]
    assert math.isclose(L,2*np.pi) and v>0
    b=cfg["initial_carrier_band"]
    source=cfg["input_source_momentum_coefficients_in_order_minus1_to_1"]
    durations=cfg["read_times_in_pi"]
    nq=cfg["quadrature_points"]
    rows={}
    finite={}
    for a in cfg["registered_cosine_amplitudes"]:
        assert f0>abs(a)
        for t in durations:
            T=np.pi*t
            for g in gaps:
                coh,kick=ideal(T,g,f0,a,v,nq)
                finer,_=ideal(T,g,f0,a,v,2*nq)
                assert abs(coh-finer)<2e-13
                p_x,p_y=(1+coh.real)/2,(1+coh.imag)/2
                code=f"a={a:g},t/pi={t:g},E={g:g}"
                rows[code]={"gap":g,"coherence":cpair(coh),"ramsey_X_plus_Y_plus":[p_x,p_y],
                            "visibility":abs(coh),"kick_at_fixed_energy":kick,
                            "carrier_kinetic_gain":float(v*kick),"interaction_energy_drop":float(v*kick)}
                if t==2:
                    assert abs(coh-np.exp(-1j*g*f0*T))<2e-13 and abs(kick)<1e-13
    for K in cfg["cutoffs"]:
        level={}
        max_coh,max_kick,max_balance=0.,0.,0.
        floors=[]
        for t in durations:
            T=np.pi*t
            z=2*max_energy*max(map(abs,cfg["registered_cosine_amplitudes"]))/v
            nu=tail_bound(z,K+1-b)
            full_turn=math.isclose(v*T/L, round(v*T/L),abs_tol=1e-13)
            error=((0 if full_turn else 1)+T*z*v/4)*nu
            row={}
            for a in cfg["registered_cosine_amplitudes"]:
                for g in gaps:
                    ideal_coh,ideal_kick=ideal(T,g,f0,a,v,nq)
                    coh,kick,floor,ledger=numerical(K,g,f0,a,v,T,source)
                    floors.append(floor)
                    de=abs(coh-ideal_coh)
                    dp=abs(kick-ideal_kick)
                    assert de<error+8e-13 and dp<=2*abs(a)*g*error/v+4e-12
                    max_coh=max(max_coh,de)
                    max_kick=max(max_kick,dp)
                    max_balance=max(max_balance,abs(ledger))
                    if g==max_energy:
                        row[str(a)]={"coherence":cpair(coh),"kick":kick}
            level[str(t)]={"all_input_vector_error_bound":error,"extreme_gap":row}
        a=abs(cfg["registered_cosine_amplitudes"][0])
        ns=np.arange(-K,K+1)
        edge_h=np.diag(v*ns+f0*max_energy)+np.diag(np.full(2*K,a*max_energy/2),1)
        edge_h+=np.diag(np.full(2*K,a*max_energy/2),-1)
        ee,ev=np.linalg.eigh(edge_h)
        high_coh=np.dot(abs(ev[-1,:])**2, np.exp(-1j*ee*L/v))
        desired=np.exp(-1j*max_energy*f0*L/v)
        assert abs(high_coh-desired)>.5
        finite[str(K)]={"by_time_pi":level,"worst_observed_coherence_error_on_registered_windows":max_coh,
                        "worst_observed_kick_error_on_registered_windows":max_kick,
                        "numerical_energy_balance_residual":max_balance,"nonnegative_spectral_floor":min(floors),
                        "deliberately_outside_initial_band_at_n_plus_K":{
                            "full_turn_coherence":cpair(high_coh),"distance_from_ideal_coherence":abs(high_coh-desired)}}
    K=cfg["cutoffs"][-1]
    D=L/v
    # The trivial vK energy shift contributes no error to any probability.
    hnorm=v*K+max_energy*(f0+max(map(abs,cfg["registered_cosine_amplitudes"])))
    half=(finite[str(K)]["by_time_pi"]["2.0"]["all_input_vector_error_bound"]+
          D*cfg["loaded_joint_hamiltonian_norm_halfwidth"]+hnorm*cfg["max_write_trigger_time_halfwidth"]+
          cfg["source_state_trace_distance"]+cfg["readout_systematic_and_sampling_per_probability"])
    # The finite momentum operator has bounded spectral radius K. The readout
    # is an endpoint difference, so the preparation affects both endpoints.
    momentum_budget=2*K*(D*cfg["loaded_joint_hamiltonian_norm_halfwidth"]+
                           hnorm*cfg["max_write_trigger_time_halfwidth"]+
                           2*cfg["source_state_trace_distance"])+cfg["registered_mean_momentum_readout_halfwidth"]
    momentum_budget+=2*max_energy*max(map(abs,cfg["registered_cosine_amplitudes"]))*max(
        row["all_input_vector_error_bound"] for row in finite[str(K)]["by_time_pi"].values())/v
    return {"gaps":gaps,"full_turn_effective_time":D*f0,"ideal":rows,"finite":finite,
            "K18_probability_halfwidth_at_full_turn":half,
            "K18_mean_impulse_halfwidth_all_registered_windows":momentum_budget}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=2e-11,rel_tol=1e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    action=parser.add_mutually_exclusive_group()
    action.add_argument("--write",action="store_true")
    action.add_argument("--check",action="store_true")
    ns=parser.parse_args()
    results=compute(json.loads((HERE/"inputs.json").read_bytes()))
    dest=HERE/"results.json"
    if ns.write:
        dest.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8")
    elif not same(results,json.loads(dest.read_text(encoding="utf8"))):
        raise SystemExit("3009 verification failed")
    else:
        print("3009 finite positive transport, all-input bounds, partial-window and work checks passed")
