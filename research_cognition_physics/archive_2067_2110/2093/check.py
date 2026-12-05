"""Exact stationary address transfer with a finite mark space and evanescent propagation."""
import argparse
import hashlib
import json
from math import ceil, log, log1p, sqrt
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def rounded(x):
    return float(f"{float(x):.10g}")


def norm(a):
    return np.linalg.norm(a,ord=2)


def numbers(x,gap):
    y=x+gap
    assert 0<x<4 and y>4
    v=sqrt(x*(4-x))
    gain=1/sqrt(y*(y-4))
    rho=2/(y-2+1/gain)
    return v,gain,rho


def original_mark_basis():
    z=np.exp(2j*np.pi/3)
    shift=np.roll(np.eye(3),1,axis=0)
    phase=np.diag([1,z,z*z])
    marks=np.stack([(np.linalg.matrix_power(shift,a)@np.linalg.matrix_power(phase,b)).ravel()/sqrt(3)
                    for a in range(3) for b in range(3)],axis=1)
    np.testing.assert_allclose(marks.conj().T@marks,np.eye(9),atol=2e-15)
    fourier=z**np.outer(np.arange(3),np.arange(3))/sqrt(3)
    chirp=np.diag([1,1,z])
    pending=[phase]
    seen=set()
    while pending:
        current=pending.pop()
        overlaps=abs(marks.conj().T@(current.ravel()/sqrt(3)))
        index=int(np.argmax(overlaps))
        assert index and abs(overlaps[index]-1)<1e-12
        if index not in seen:
            seen.add(index)
            pending.extend(w@current@w.conj().T for w in [fourier,chirp])
    assert seen==set(range(1,9))
    return marks


def effective(x,positions,labels,cfg):
    v,gain,rho=numbers(x,cfg["gap"])
    distances=abs(positions[:,None]-positions)
    d0=cfg["exchange"]**2*gain
    V=d0*((-rho)**distances)*(labels.conj().T@labels)
    eye=np.eye(len(positions))
    t=np.linalg.solve(eye+1j*V/v,V)
    phases=np.diag(np.exp(1j*np.arccos(1-x/2)*positions))
    reflected=-1j*phases@t@phases/v
    transmitted=eye-1j*phases.conj().T@t@phases/v
    out=np.vstack([transmitted,reflected])
    np.testing.assert_allclose(out.conj().T@out,eye,atol=1e-12)
    ideal_t=d0/(1+1j*d0/v)
    ideal=np.vstack([(1-1j*ideal_t/v)*eye,-1j*ideal_t*phases@phases/v])
    off=t-np.diag(np.diag(t))
    wrong=np.sum(abs(off)**2)*2/(v*v*len(positions))
    return out,norm(out-ideal),wrong


def full_chain(x,positions,labels,cfg):
    """Direct site recurrence with evanescent and travelling modes in distinct internal channels."""
    N=len(positions)
    q=labels.shape[0]
    channels=N+q
    n=int(positions[-1])+1
    v,_,rho=numbers(x,cfg["gap"])
    z=np.exp(1j*np.arccos(1-x/2))
    lead=np.r_[[z]*N,[-rho]*q]
    free_diag=np.r_[[x-2]*N,[x+cfg["gap"]-2]*q]
    mat=np.kron(np.eye(n),np.diag(free_diag)).astype(complex)
    def block(i):
        return slice(channels*i,channels*(i+1))
    for i in range(n-1):
        mat[block(i),block(i+1)]=np.eye(channels)
        mat[block(i+1),block(i)]=np.eye(channels)
    for i,p in enumerate(positions):
        coupling=np.zeros((channels,channels),complex)
        coupling[N:,i]=cfg["exchange"]*labels[:,i]
        coupling[i,N:]=cfg["exchange"]*labels[:,i].conj()
        mat[block(p),block(p)]-=coupling
    for i in [0,n-1]:
        mat[block(i),block(i)]+=np.diag(lead)
    input_modes=np.zeros((n*channels,N),complex)
    input_modes[:N]=1j*sqrt(v)*np.eye(N)
    field=np.linalg.solve(mat,input_modes).reshape(n,channels,N)
    tr=field[-1,:N]*sqrt(v)/z**(n-1)
    re=field[0,:N]*sqrt(v)-np.eye(N)
    return np.vstack([tr,re])


def add_bounds(x,N,q,d,cfg):
    v,gain,rho=numbers(x,cfg["gap"])
    a0=cfg["exchange"]**2*gain
    a=a0*(1+rho**d)/(1-rho**d)
    rows=(N//(q+1))*(q+1)/q
    lower=2*a0*a0*rows*rho**(2*q*d)/(N*v*v*(1+(a/v)**2)**3)
    upper_amplitude=sqrt(2)/v*(2*a0*rho**(q*d)/(1-rho**(q*d)))
    return lower,upper_amplitude


def run(cfg):
    old=json.loads((HERE/cfg["parent_parameters"]).read_bytes())
    assert [old[k] for k in ["hopping","stop_gap","exchange","read_center"]]==[cfg[k] for k in ["hop","gap","exchange","read_center"]]
    assert cfg["hop"]==1
    mark=original_mark_basis()
    rng=np.random.default_rng(18)
    # Nonorthogonal complex marks independently check the conjugation convention.
    test=rng.normal(size=(2,3))+1j*rng.normal(size=(2,3))
    test/=np.linalg.norm(test,axis=0)
    sites=np.arange(3)*2
    for x in [1.65,1.7,1.75]:
        np.testing.assert_allclose(effective(x,sites,test,cfg)[0],full_chain(x,sites,test,cfg),atol=1e-12)
    x=cfg["read_center"]
    _,guarded,wrong8=effective(x,np.arange(8),mark[:,1:],cfg)
    assert guarded<1e-12 and wrong8<1e-25
    rows=[]
    for N,q,d in [(cfg["compact_device_sites"],cfg["compact_mark_directions"],cfg["compact_spacing_sites"]),
                  (cfg["large_device_sites"],cfg["active_mark_directions"],cfg["spacing_sites"])]:
        lab=mark[:,1+np.arange(N)%q]
        _,err,wrong=effective(x,np.arange(N)*d,lab,cfg)
        low,up=add_bounds(x,N,q,d,cfg)
        assert low<=wrong<=err**2+1e-18 and err<=up+1e-14
        rows.append({"N":N,"q":q,"d":d,"center_actual_one_sided_isometry_distance":rounded(err),
                     "center_averaged_named_address_error":rounded(wrong),
                     "center_lower_for_any_q_dimensional_tags":rounded(low),
                     "center_uniform_isometry_upper_for_periodic_tags":rounded(up)})
    lo,hi=cfg["read_band"]
    n,q,d=cfg["large_device_sites"],cfg["active_mark_directions"],cfg["spacing_sites"]
    v=min(numbers(lo,cfg["gap"])[0],numbers(hi,cfg["gap"])[0])
    _,gain,rho=numbers(lo,cfg["gap"])
    K=2*cfg["exchange"]**2*gain*rho**(q*d)/(1-rho**(q*d))
    eta=sqrt(2)*K/v
    shots=cfg["number_of_arrivals"]
    single_reflect=(numbers(x,cfg["gap"])[1]**2)/(numbers(x,cfg["gap"])[0]**2+numbers(x,cfg["gap"])[1]**2)
    # Lower over the whole spectrum for the compact nine-address device.
    n0,q0,d0=cfg["compact_device_sites"],cfg["compact_mark_directions"],cfg["compact_spacing_sites"]
    _,amin,rmin=numbers(hi,cfg["gap"])
    amax=gain*(1+rho**d0)/(1-rho**d0)
    vmax=max(numbers(e,cfg["gap"])[0] for e in [lo,hi])
    assert hi<2 and cfg["exchange"]==1
    floor_band=2*amin**2*((n0//(q0+1))*(q0+1)/q0)*rmin**(2*q0*d0)/(n0*vmax**2*(1+(amax/v)**2)**3)
    return {"exact_eight_for_eight_tags":True,"center_cases":rows,"all_band_large_device":{
        "rho_upper":rounded(rho),"one_iteration_half_diamond_upper":rounded(eta),
        "one_named_error_probability_upper":rounded(eta**2),"m_conditioned_on_all_input_ready":shots,
        "m_iteration_full_process_upper":rounded(min(1,shots*eta)),
        "central_ideal_reflection_all_addresses":rounded(single_reflect)},
        "nine_address_any_eight_tags_uniform_one_arrival_error_lower_over_band":rounded(floor_band),
        "conservative_independent_uniform_labelled_trials_for_95_percent_one_observed_wrong":
            ceil(log(.05)/log1p(-floor_band))}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(run(json.loads((HERE/"inputs.json").read_bytes())),indent=2)+"\n").encode()
    dest=HERE/"results.json"
    if args.check:
        if dest.read_bytes()!=data:
            raise SystemExit("address transfer or material capacity bounds differ")
    else:
        dest.write_bytes(data)
    print("2093 tag dimension and spatial protection",hashlib.sha256(data).hexdigest()[:12])
