"""Filled physical partner orbitals, cyclic drive and work in the ring/bridge window."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def adjoint_z(b):
    c,s=math.cos(b),math.sin(b)
    return np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])


def partner(b,m,gamma):
    a=adjoint_z(b)
    hop=gamma*np.linalg.matrix_power(a,m)@(a-np.eye(3))
    zero=np.zeros_like(hop)
    return np.block([[zero,hop.T],[hop,zero]])


def propagate(h,time):
    levels,vecs=np.linalg.eigh(h)
    return (vecs*np.exp(-1j*levels*time))@vecs.conj().T


def freq(b,cfg):
    return math.sqrt(cfg["hopping"]/(2*cfg["inertia"]))*math.sin(b/2)


def fast_ring_work(cfg,hold_time):
    # At zero commuting flux each colour can be followed in a rotating corner basis.
    t=cfg["hopping"]
    h=-t*(np.roll(np.eye(4),1,axis=0)+np.roll(np.eye(4),-1,axis=0))
    levels,vecs=np.linalg.eigh(h)
    ramp=cfg["linear_ramp_duration"]
    rate=(cfg["plateau_angle"]-cfg["initial_angle"])/ramp
    marker=np.diag([0.,1.,1.,0.])/2
    total=0.
    for sign in (-1,1):
        up=propagate(h+sign*rate*marker,ramp)
        down=propagate(h-sign*rate*marker,ramp)
        final=down@propagate(h,hold_time)@up@vecs[:,0]
        total+=float(np.dot((levels-levels[0])[1:],abs(vecs[:,1:].conj().T@final)**2))
    return (cfg["directions"]-1)*total


def pulse(cfg,m,gamma,steps,ramp):
    b0,b1=cfg["initial_angle"],cfg["plateau_angle"]
    w0,w1=freq(b0,cfg),freq(b1,cfg)
    levels,vecs=np.linalg.eigh(partner(b0,m,gamma))
    occupied=vecs[:,:2].astype(complex)
    transfer=np.eye(2)

    def evolve(b,duration):
        nonlocal occupied, transfer
        occupied=propagate(partner(b,m,gamma),duration)@occupied
        w=freq(b,cfg)
        co,si=math.cos(w*duration),math.sin(w*duration)
        transfer=np.array([[co,w0/w*si],[-w/w0*si,co]])@transfer

    for start,end in [(b0,b1),(b1,b0)]:
        if ramp:
            for k in range(steps):
                evolve(start+(end-start)*(k+.5)/steps,ramp/steps)
        if start==b0:
            evolve(b1,cfg["plateau_phase"]/w1)
    probabilities=np.sum(abs(vecs.conj().T@occupied)**2,axis=1)
    per_root=probabilities[-2:].sum()/2
    assert probabilities[2:4].sum()<1e-17 and abs(probabilities.sum()-2)<1e-11
    assert abs(np.linalg.det(transfer)-1)<2e-12
    per_real=(np.sum(transfer**2)-2)/4
    partner_work=4*w0*per_root
    bridge_work=4*w0*per_real
    return {"partner_excitation_per_root":per_root, "bosons_per_real_bridge":per_real,
            "partner_energy_left":partner_work,"bridge_energy_left":bridge_work,
            "soft_work":partner_work+bridge_work}


def calculate(cfg):
    t,I=cfg["hopping"],cfg["inertia"]
    assert cfg["rank"]==2 and cfg["directions"]==3
    gamma=math.sqrt(t/(8*I))
    b0,b1=cfg["initial_angle"],cfg["plateau_angle"]
    w0,w1=freq(b0,cfg),freq(b1,cfg)
    hold=cfg["plateau_phase"]/w1
    wprime=.5*math.sqrt(t/(2*I))*math.cos(b1/2)
    fast=fast_ring_work(cfg,hold)
    static=[]
    for b in cfg["static_angles"]:
        w=freq(b,cfg)
        spectra=[np.linalg.eigvalsh(partner(b,m,gamma)) for m in cfg["connections"]]
        for spectrum in spectra:
            assert np.allclose(spectrum,[-w,-w,0.,0.,w,w],atol=1e-20,rtol=1e-12)
        static.append({"angle":b,"bridge_zero_point":2*w,"partner_filled_energy":spectra[0][:2].sum(),
                       "net_soft_energy_if_all_six_filled":2*w+spectra[0].sum()})
    results=[]
    for m in cfg["connections"]:
        delta=(m+.5)*(b1-b0)
        sudden=pulse(cfg,m,gamma,1,0.)
        assert math.isclose(sudden["partner_excitation_per_root"],
                            (math.sin(delta)*math.sin(cfg["plateau_phase"]))**2,abs_tol=1e-13)
        n=(w1/w0-w0/w1)**2 * math.sin(cfg["plateau_phase"])**2/4
        assert abs(sudden["bosons_per_real_bridge"]-n)<1e-13
        # Plateau impulse below is for a quarter period. The roots are both occupied.
        assert abs(cfg["plateau_phase"]-math.pi/2)<1e-14
        impulse=wprime*hold*(2*math.cos(delta)-(w1/w0+w0/w1))
        coarse=pulse(cfg,m,gamma,cfg["ramp_steps"],cfg["linear_ramp_duration"])
        finite=pulse(cfg,m,gamma,2*cfg["ramp_steps"],cfg["linear_ramp_duration"])
        assert abs(coarse["partner_excitation_per_root"]-finite["partner_excitation_per_root"])<1e-10
        assert abs(coarse["bosons_per_real_bridge"]-finite["bosons_per_real_bridge"])<1e-10
        results.append({"connection":m,"sudden":sudden,"sudden_plateau_impulse":impulse,
                        "finite_linear_ramp":finite,
                        "conditional_fast_plus_soft_work":finite["soft_work"]+fast,
                        "axis_partner_induced_mass_at_initial_angle":(m+.5)**2/(2*w0)})
    angle=b0/math.sqrt(2)
    tangents=np.exp(1j*np.array([angle,angle,0.]))-1
    hessian=t*(np.vdot(tangents,tangents).real*np.eye(3)-np.outer(tangents,tangents.conj()))/4
    curvature=np.linalg.eigvalsh(hessian)[1:]
    diagonal_zero=np.sqrt(curvature/(2*I)).sum()
    partner_filled=np.linalg.eigvalsh(partner(angle,0,gamma))[:2].sum()
    diagonal_total=diagonal_zero+partner_filled
    assert math.isclose(diagonal_total,2*(math.sqrt(2)-1)*freq(angle,cfg),rel_tol=2e-14)
    return {"gamma":gamma,"plateau_time":hold,"partner_and_bridge_static":static,
            "equal_length_diagonal_leading_residual":diagonal_total,
            "fast_ring_residual_work_on_commuting_path":fast,
            "bare_actuator_peak_relative_kinetic_energy":I*((b1-b0)/cfg["linear_ramp_duration"])**2/4,
            "drives":results}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-8,abs_tol=1e-18)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    result=calculate(cfg)
    path=HERE/"results.json"
    if p.parse_args().check:
        assert equal(result,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3339 clamped partner spectra, neutral cyclic evolution, fast-ring work and bridge work verified")
