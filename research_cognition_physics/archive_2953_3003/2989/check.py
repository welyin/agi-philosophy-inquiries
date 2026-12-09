"""Impulse and finite two-position support interference on the actual second A/L splitter."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def shape(u,cap,theta):
    maximum=math.pi*(1-u/math.hypot(u,4*cap))
    cycles=math.ceil(theta/maximum)
    gap=u/(1-theta/(cycles*math.pi))
    hopping=math.sqrt((gap-u)*(gap+u))/4
    return cycles,hopping,cycles*2*math.pi/gap


def pair_output(u,hop,duration):
    # Exact evolution from one electron per site in the pair's singlet.
    h=np.array([[0,-2*hop],[-2*hop,u]])
    energy,modes=np.linalg.eigh(h)
    return modes@(np.exp(-1j*energy*duration)*modes[0].conj())


def ordinary_split(psi,i,scalar):
    v=np.zeros(8)
    v[i]=1/math.sqrt(2)
    v[i+4]=-1/math.sqrt(2)
    return psi+(scalar-1)*v*np.vdot(v,psi)


def receive(psi,addr,amp,other_scalar):
    p=ordinary_split(psi,addr,amp)
    for site in range(4):
        if site!=addr:
            p=ordinary_split(p,site,other_scalar)
    return p[4:]


def material(u,hop,dt,gamma,uslope,h,theta):
    denom=u*u+16*hop*hop
    factor=8*dt*hop*hop*(-u*gamma-uslope)/denom
    branches=[pair_output(u+uslope*e,hop*math.exp(-gamma*e),dt) for e in (-h,+h)]
    phases=np.vdot(branches[0],branches[1])
    nominal=pair_output(u,hop,dt)
    np.testing.assert_allclose(nominal,[np.exp(1j*theta),0],atol=1.e-13)
    # Independent check of sign and time integration from full dynamical eigenvectors.
    ts,weights=np.polynomial.legendre.leggauss(140)
    derivative=np.array([[0,2*gamma*hop],[2*gamma*hop,uslope]])
    expected=0.
    for point,w in zip(ts,weights):
        state=pair_output(u,hop,dt*(1+point)/2)
        expected-=dt*w/2*np.vdot(state,derivative@state).real
    np.testing.assert_allclose(expected,factor,atol=3.e-12)
    return factor,branches,phases


def compute():
    cfg=read(HERE/"inputs.json")
    old_cfg=read(HERE/cfg["source_protocol"])
    old_results=read((HERE/cfg["source_protocol"]).with_name("results.json"))
    assert old_cfg["field_gap"]==cfg["link_detuning"]
    assert old_cfg["dwell_in_units_of_pi"]==cfg["time_choice_over_pi"]["on"]
    geometry=read(HERE/cfg["original_bulk_elasticity"])
    u=read(HERE/cfg["finite_U"])["finite_onsite_U"]
    eta=geometry["length_elasticity"]
    first=math.pi*cfg["first_split_angle_over_pi"]
    theta=math.pi*cfg["second_split_angle_over_pi"]
    cycles,hop,dt=shape(u,cfg["hopping_ceiling"],theta)
    h=cfg["clamp_half_displacement_in_bond_strain"]
    assert hop*math.exp(eta*h)<cfg["hopping_ceiling"]
    beta=np.exp(1j*theta)
    a=(1+np.exp(1j*first))/2
    l=(1-np.exp(1j*first))/2
    addr=cfg["addressed_pair"]
    axes=np.array([[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]])/2
    rows={}
    for key,slope in (("qualified",cfg["candidate_U_slope"]),("same_unstrained",cfg["comparison_U_slope"])):
        impulse,branches,C=material(u,hop,dt,eta,slope,h,theta)
        material_rows={}
        for clock,t_over_pi in cfg["time_choice_over_pi"].items():
            by_axis=[]
            delay=np.exp(-1j*cfg["link_detuning"]*math.pi*t_over_pi)
            for k,axis in enumerate(axes):
                psi=np.concatenate([a*axis,l*delay*np.exp(2j*math.pi*k/3)*axis])
                singlet=abs(psi[addr]-psi[addr+4])**2/2
                outputs=[receive(psi,addr,col[0],beta) for col in branches]
                donor_sink=np.vdot(outputs[0],outputs[1])
                acceptance=1-singlet*sum(abs(col[1])**2 for col in branches)/2
                receipt=(1-singlet)+singlet*C
                old=receive(psi,addr,beta,beta)
                loss_by_branch=[singlet*abs(col[1])**2 for col in branches]
                entry=dict(pair_singlet=singlet,impulse_to_strain=singlet*impulse,
                           uninstrumented_B=np.vdot(old,old).real,
                           mean_Y=receipt.imag,measured_finite_difference=receipt.imag/(2*h),
                           geometry_sensor_bias_vs_derivative=receipt.imag/(2*h)-singlet*impulse,
                           residual_doublon_by_branch=loss_by_branch,
                           charge_release_work_by_branch=[(u+slope*strain)*prob for strain,prob
                                                          in zip((-h,h),loss_by_branch)],
                           B_with_all_singly_returned=sum(np.vdot(v,v).real for v in outputs)/2,
                           all_singly_returned=acceptance,
                           controlled_joint_B_times_Y=donor_sink.imag)
                assert abs(entry["mean_Y"])<=1 and abs(donor_sink.imag)<=entry["B_with_all_singly_returned"]
                by_axis.append(entry)
            material_rows[clock]=by_axis
        rows[key]=dict(singlet_impulse=impulse,finite_probe_singlet_Y=C.imag,
                       loaded=material_rows)
    old=[x["uninstrumented_B"] for x in rows["qualified"]["loaded"]["on"]]
    np.testing.assert_allclose(old,old_results["probabilities"]["active"]["arrival_by_axis"],atol=1.e-13)
    np.testing.assert_allclose([x["pair_singlet"] for x in
                        rows["qualified"]["loaded"]["on"]],[.25,.0625,.0625],atol=1.e-13)
    e0=cfg["operator_norm_halfwidth_per_clamp_arm_during_gate"]
    deterministic=2*dt*e0 + cfg["pointer_analysis_and_route_removal_bias"]+cfg["input_and_downstream_effect_bias"]
    stat=math.sqrt(2*math.log(2*cfg["simultaneous_settings"]/cfg["family_failure"])/cfg["signed_Y_trials_per_setting"])
    stat_long=math.sqrt(2*math.log(2*cfg["simultaneous_settings"]/cfg["family_failure"])/cfg["high_exposure_trials_per_setting"])
    return dict(cycles=cycles,hopping=hop,duration=dt,epsilon_probe=h,
                max_doublon_in_nominal_singlet=(4*hop/math.hypot(u,4*hop))**2,
                calibrated_hopping_at_endpoints=[hop*math.exp(eta*h),hop*math.exp(-eta*h)],
                signed_readout_systematic_halfwidth=deterministic,sampling_halfwidth=stat,
                total_signed_readout_halfwidth=deterministic+stat,high_exposure_halfwidth=deterministic+stat_long,
                materials=rows)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for m,n in zip(a,b):
            compare(m,n)
    else:
        np.testing.assert_allclose(a,b,atol=3.e-12,rtol=5.e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    opt=parser.add_mutually_exclusive_group(required=True)
    opt.add_argument("--write",action="store_true")
    opt.add_argument("--check",action="store_true")
    args=parser.parse_args()
    target=HERE/"results.json"
    value=compute()
    if args.write:
        target.write_text(json.dumps(value,indent=2)+"\n",encoding="utf8")
    else:
        compare(value,read(target))
        print("2989 original splitters, pulse impulse, finite clamp and joint arrival record verified.")

