"""Resolve a named calorimeter's heat current using an independent equilibrium noise test."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def scattering(reflectance,absorption,phase):
    r=math.sqrt(reflectance)
    t=math.sqrt(1-reflectance)
    beta=absorption/(1-reflectance)
    bright=np.array([math.sqrt(1-beta),math.sqrt(beta/2),math.sqrt(beta/2)])
    dark=np.array([0.,1.,-1.])/math.sqrt(2)
    u=np.zeros((4,4),dtype=complex)
    u[0,0]=r
    u[0,1:]=u[1:,0]=1j*t*bright
    u[1:,1:]=np.eye(3)+(r-1)*np.outer(bright,bright)
    u[1:,1:]+=(np.exp(1j*phase)-1)*np.outer(dark,dark)
    assert np.max(abs(u.conj().T@u-np.eye(4)))<1e-12
    assert np.allclose(u,u.T)
    return u


def fock_variance(stay,mean):
    # Rotate the other three identical thermal inputs to one matching mode.
    angle=math.acos(math.sqrt(stay))
    ratio=mean/(1+mean)
    value=0.
    for total in range(28):
        grid=np.arange(total+1)
        edges=np.sqrt((grid[1:])*(total-grid[:-1]))
        gen=np.diag(edges,1)+np.diag(edges,-1)
        numbers,basis=np.linalg.eigh(gen)
        motion=(basis*np.exp(-1j*angle*numbers))@basis.T
        prob=(1-ratio)**2*ratio**total
        value+=prob*float(np.sum((grid[:,None]-grid[None,:])**2*abs(motion)**2))
    tail_start=28
    # Per initial basis state squared change <= total**2.
    ratio_majorant=ratio*((tail_start+2)/(tail_start+1))*((tail_start+1)/tail_start)**2
    tail=(1-ratio)**2*ratio**tail_start*(tail_start+1)*tail_start**2/(1-ratio_majorant)
    return value,tail


def calculate(cfg):
    parent=json.loads((HERE/cfg["parent"]).read_bytes())
    r2=parent["old_per_encounter_R"]
    a=parent["same_reflected_power_distinct_material"]["absorbed_three_hits_common_and_independent"][0]/(1+r2+r2**2)
    ns=np.array(cfg["test_occupations"])
    n=cfg["equilibrium_occupation"]
    vcoef=2*n*(1+n)
    ref=scattering(r2,a,0.)
    rows=[]
    for angle in cfg["phases_over_pi"]:
        u=scattering(r2,a,math.pi*angle)
        assert np.max(abs(u[:2,:]-ref[:2,:]))<1e-13
        assert np.max(abs(u[:,:2]-ref[:,:2]))<1e-13
        p=abs(u)**2
        output=p@ns
        flow=output-ns
        assert abs(flow.sum())<1e-12
        stay=p[2,2]
        variance=vcoef*(1-stay)
        raw,tail=fock_variance(stay,n)
        assert abs(variance-raw)<tail+1e-12
        g=variance/vcoef-p[2,0]-p[2,1]
        predicted=p[2,0]*(ns[0]-ns[2])+p[2,1]*(ns[1]-ns[2])+g*(ns[3]-ns[2])
        assert abs(g-p[2,3])<1e-12 and abs(predicted-flow[2])<1e-12
        rows.append(dict(phase_over_pi=angle,material_exchange=round(g,12),
                         energy_gain_u=round(float(flow[2]),12),
                         visible_output=[round(float(v),12) for v in output[:2]],
                         equilibrium_number_change_variance=round(float(variance),12)))
    assert rows[0]["energy_gain_u"]<0<rows[-1]["energy_gain_u"]
    return dict(round=2454,one_visit_positive_absorption=round(a,12),
                optical_to_each_receiver=round(abs(ref[2,0])**2,12),
                other_visible_to_each_receiver=round(abs(ref[2,1])**2,12),
                heat_prediction_error_from_noise_only=round(float(abs(ns[3]-ns[2])*cfg["variance_calibration_absolute_error"]/vcoef),12),
                rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=calculate(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if check or path.exists():
        assert json.loads(path.read_bytes())==result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2454 primary",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
