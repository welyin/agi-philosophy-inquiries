"""Portable marker+battery, even/odd end orbitals and time-resolved readout."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
spec=importlib.util.spec_from_file_location("old_links",HERE/"../3377/check.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
I=np.eye(2)
SIG=old.SIG
SHEAR=CFG["shear"]
F,ONS,U,V=old.params(SHEAR)
GAP=CFG["high_orbital_gap"]
ETA=old.P["TR_even_AA_spin_hopping"]
CLOCK=CFG["internal_clock_angular_frequency"]
TAU1=np.array([0,0,1,1,1,1,0,0],float)
HIGH=np.array([0,0,0,0,1,1,1,1],float)
BPOS=np.array([0,0,1,1,0,0,1,1],float)


def model(k,mode="differential",mark_detuning=0.):
    """Q=+ sector in the order A low, B low, A high, B high; spin inside."""
    k=np.asarray(k)
    phase=np.concatenate([np.ones(k.shape[:-1]+(1,)),np.exp(-1j*k)],axis=-1)
    bridge=(phase@U)[...,None,None]*I+1j*np.einsum("...v,vab->...ab",phase@V,SIG)
    h=np.zeros(k.shape[:-1]+(8,8),complex)
    sites=np.array([ONS[0],ONS[1],ONS[0]+GAP,ONS[1]+GAP])
    h+=np.diag(np.repeat(sites,2)+mark_detuning*TAU1)
    for a in [0,4]:
        h[...,a+2:a+4,a:a+2]=bridge
        h[...,a:a+2,a+2:a+4]=bridge.conj().swapaxes(-1,-2)
    same_side=2*ETA*np.sin(k[...,0])[...,None,None]*SIG[0]
    if mode=="differential":
        h[...,0:2,4:6]=same_side
        h[...,4:6,0:2]=same_side
    if mode=="common":
        h[...,0:2,0:2]+=same_side
        h[...,4:6,4:6]+=same_side
    return h


def spectrum():
    out=[]
    for mode in ["differential","common","no_AA"]:
        ks=F.T@old.OBL
        e0=np.linalg.eigvalsh(model(ks*0,mode))
        delta=1e-6
        node=np.diff(np.linalg.eigvalsh(model(ks*delta,mode))[:4])[[0,2]]/(2*delta)
        finite=[]
        for mag in CFG["fourier_momenta"]:
            k=ks*mag
            e,v=np.linalg.eigh(model(k,mode))
            e=e[:4]
            residue=(abs(v[:2,:4])**2).sum(axis=0)
            reference=np.linalg.eigvalsh(model(k,"no_AA"))[:4]
            perturb=2*ETA*abs(np.sin(k[0]))
            gap=np.linalg.eigvalsh(model(k,"no_AA"))[4]-max(reference)
            bound=perturb**2/(gap-perturb) if perturb else 0.
            if mode=="differential":
                assert max(abs(e-reference))<bound
            finite.append({"q":mag,"low_four_energies":e.tolist(),"park_A_low_spectral_weights":residue.tolist(),
                           "outer_minus_inner_energy_sum":e[0]+e[3]-e[1]-e[2],
                           "max_displacement_from_ideal":max(abs(e-reference)),
                           "differential_energy_error_bound":bound})
        out.append({"coupler":mode,"node_centers":e0[[0,2]].tolist(),"oblique_node_speeds":node.tolist(),"finite":finite})
    m=CFG["extra_marker_detuning_test"]
    ep=np.linalg.eigvalsh(model(ks*1e-6,"differential",m))
    return {"couplers":out,"extra_mark_energy":m,"detuned_node_speeds":(np.diff(ep[:4])[[0,2]]/2e-6).tolist()}


def flights(mode):
    n=CFG["periodic_cells_each_direction"]
    grid=np.moveaxis(np.indices((n,n,n)),0,-1)*2*math.pi/n
    h=model(grid,mode)
    energy,vec=np.linalg.eigh(h)
    initial=np.zeros(h.shape[:-1],complex)
    initial[...,0]=1
    def evolve(state,t):
        coeff=np.einsum("...ji,...j->...i",vec.conj(),state)*np.exp(-1j*energy*t)
        return np.einsum("...ij,...j->...i",vec,coeff)
    def read(states,t):
        real=[np.fft.ifftn(state,axes=(0,1,2)) for state in states]
        prob=sum(abs(v)**2 for v in real)
        weights=prob.sum(axis=(0,1,2))
        assert abs(sum(weights)-1)<2e-12
        marg=prob[1,0,0]
        pa=marg[:2].sum()
        pa_high=marg[4:6].sum()
        mark=weights@TAU1
        site=ONS[0]*(1-weights@BPOS)+ONS[1]*(weights@BPOS)+GAP*(weights@HIGH)
        total=sum(np.einsum("...i,...ij,...j->...",v.conj(),h,v).real.mean() for v in states)
        return {"t":t,"P_A_neighbor_low":pa,"P_A_neighbor_any_orbital":pa+pa_high,
                "P_B_anywhere":weights@BPOS,"P_high_anywhere":weights@HIGH,"P_marker_excited":mark,
                "internal_clock_P_yplus":(1+math.sin(CLOCK*t))/2,
                "marker_energy_gain":CFG["mark_and_bank_quantum_energies"][0]*mark,
                "bank_energy_gain":-CFG["mark_and_bank_quantum_energies"][1]*mark,
                "orbital_and_site_gain":site-ONS[0],"transfer_energy":total-site,
                "work_added_after_launch":total-ONS[0]}
    seq=[read([evolve(initial,t)],t) for t in CFG["times"]]
    t=CFG["intermediate_meter_time"]
    middle=evolve(initial,t)
    split=[evolve(middle*mask,t) for mask in [TAU1,1-TAU1]]
    mid=read(split,2*t)
    assert max(abs(r["work_added_after_launch"]) for r in seq)<1e-12
    # A pi phase on the physical marker also acts on every high orbital it tags.
    echo=read([evolve(middle*(1-2*TAU1),t)],2*t)
    assert abs(mid["P_B_anywhere"]-(seq[-1]["P_B_anywhere"]+echo["P_B_anywhere"])/2)<1e-12
    return {"coupler":mode,"uninterrupted":seq,"with_midpoint_unread_meter":mid,"with_midpoint_pi":echo}


def compute():
    return {"spectrum":spectrum(),"finite_lattice":[flights(mode) for mode in ["differential","common","no_AA"]]}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=2e-7,abs_tol=3e-12),(a,b)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=compute()
    dest=HERE/"results.json"
    if args.check:
        compare(result,json.loads(dest.read_text(encoding="utf8")))
        print("3378 finite carried handoff, occupations and reflected bands verified")
    else:
        dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
