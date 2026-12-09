"""Two overlapping links recombine a which-edge marker into a locally driven energy return."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
H = 6.62607015e-34


def exp_hermitian(h, time):
    eigen, basis = np.linalg.eigh(h)
    return (basis*np.exp(-2j*math.pi*time*eigen)) @ basis.conj().T


def transfer(source, unitary):
    return unitary @ source @ unitary.conj().T


def mechanism(k_left, k_right, time, phase=0., detunings=(0.,0.,0.), dephase=False):
    # Atoms: all three matter sites filled, or dimer on left, or dimer on right.
    h = np.diag(np.array(detunings, dtype=complex))
    h[1,0], h[2,0] = k_left/2, k_right*np.exp(1j*phase)/2
    h[0,1], h[0,2] = h[1,0].conjugate(), h[2,0].conjugate()
    u = np.kron(exp_hermitian(h, time), np.eye(2))
    rho = np.diag([1.,0,0,0,0,0])
    rho = transfer(rho,u)
    x = np.array([[0,1],[1,0.]])
    # exp(-i*pi*Z_edge*X_marker/4) acts as identity for the vacuum block.
    tag = exp_hermitian(np.kron(np.diag([0.,1.,-1.]),x),1/8)
    rho = transfer(rho,tag)
    if dephase:
        rho *= np.kron(np.eye(3),np.ones((2,2)))
    pre = np.diag(rho).real.reshape(3,2)
    rho = transfer(rho,u)
    joint = np.diag(rho).real.reshape(3,2)
    center = float(sum(joint[0]))
    marker = float(sum(joint[:,1]))
    cov = float(joint[0,1]-center*marker)
    flip = np.kron(np.diag([1.,0,0]),np.eye(2))+np.kron(np.diag([0.,1,1]),x)
    final = float(np.diag(transfer(rho,flip)).real[1::2].sum())
    observables = {"tag_energy_over_gap": float(sum(pre[:,1])), "center":center, "marker_excited":marker,
            "center_excited_joint": float(joint[0,1]), "cov_center_energy_over_gap":cov,
            "excited_after_feedback":final, "energy_delivered_over_gap":marker-final}
    return {key: (0.0 if abs(value)<1e-14 else value) for key,value in observables.items()}


def build(cfg):
    k = cfg["uniform_zero_mass_exchange_hz_design_from_fig1c"]
    t0 = 1/(2*math.sqrt(2)*k)
    deph = mechanism(k,k,t0,dephase=True)
    good = mechanism(k,k,t0)
    assert abs(good["center"]-0.5)<1e-13 and abs(deph["center"]-0.5)<1e-13
    assert abs(good["energy_delivered_over_gap"]-0.5)<1e-13 and abs(deph["energy_delivered_over_gap"])<1e-13
    for ratio in [0.65,1.,1.25]:
        kr=k*ratio
        t=1/(2*math.hypot(k,kr))
        d=(k*k-kr*kr)/(k*k+kr*kr)
        for phase in [0.,0.31,-0.9]:
            check=mechanism(k,kr,t,phase=phase)
            assert abs(check["excited_after_feedback"]-d*d/2)<1e-13
            assert abs(mechanism(k,kr,t,phase=phase,dephase=True)["excited_after_feedback"]-0.5)<1e-13
    p=cfg["design"]
    amp=p["per_edge_amplitude_relative"]
    timing=p["per_pulse_timing_relative"]
    imbal=(2*amp/(1+amp**2))**2/2
    each_area=(math.pi/2)*((1+amp)*(1+timing)-1)
    diag=2*math.pi*t0*(1+timing)*p["diagonal_Hz_radius_per_pulse_after_common_shift"]
    total=(2*(each_area+diag)+p["integrated_cross_boundary_and_relative_phase_norm_both_pulses"]
           +p["initial_full_preparation_trace_error"]+p["tag_or_dephase_channel_trace_error_on_preparation"]
           +p["center_read_or_invalid_trigger_probability"]+p["feedback_flip_energy_population_error"]+p["final_marker_read_error_including_invalid"])
    coherent_upper=imbal+total
    dephased_lower=0.5-total
    separation=dephased_lower-coherent_upper
    assert separation>0
    worst_grid_error=0.
    for left in (1-amp,1,1+amp):
        for right in (1-amp,1+amp):
            for ti in (1-timing,1+timing):
                for offset in (-1,1):
                    det=offset*p["diagonal_Hz_radius_per_pulse_after_common_shift"]
                    got=mechanism(k*left,k*right,t0*ti,phase=0.2,detunings=(det,-det,0))
                    worst_grid_error=max(worst_grid_error,got["excited_after_feedback"])
    assert worst_grid_error<=coherent_upper
    gap=H*cfg["vacuum_clock_gap_hz"]
    a=cfg["optical_site_spacing_m"]
    sites=np.arange(-2,3)
    occ=np.array([[1,0,1,0,1],[0,2,0,0,1],[1,0,0,2,0]])
    assert np.array_equal(occ@sites,[0,0,0]) and np.array_equal(occ@(sites**2),[8,6,6])
    initial=cfg["proposed_microwave_bank_initial_photons"]
    gt=math.pi/(math.sqrt(initial)+math.sqrt(initial+1))
    q=math.sin(gt*math.sqrt(initial))**2
    assert math.isclose(q,math.sin(gt*math.sqrt(initial+1))**2,rel_tol=2e-14)
    assert 1-q<p["feedback_flip_energy_population_error"]
    # Explicit finite bank cut at n+1: both branches from n stay within the simulated space.
    labels=np.arange(initial+2)
    lowering=np.diag(np.sqrt(labels[1:]),1)
    jump=np.kron(np.array([[0.,1.],[0.,0.]]),lowering.T)
    jc=exp_hermitian(jump+jump.T,gt/(2*math.pi))
    bank_changes=[]
    for excited in (0,1):
        final=np.abs(jc[:,excited*len(labels)+initial]).reshape(2,-1)**2
        bank_changes.append(float(np.sum(final*(labels-initial))))
        assert abs(bank_changes[-1]-(2*excited-1)*q)<1e-12
    return {"ideal_balanced":{"pulse_ms":1000*t0,"hyperfine_gap_J":gap,
        "coherent":good,"dephased":deph,"coherent_energy_return_J":gap/2,
        "spatial_second_moment_energy_covariance_J_m2":-(a*a)*gap/2,
        "three_site_atoms_squared_position_m2_if_C":[6*a*a,8*a*a]},
        "finite_work_mode":{"g_angular_times_pulse_s":gt,"flip_probability":q,
        "coherent_p_bank_gain_q_loss":[q/2,0.],"dephased_p_bank_gain_q_loss":[q/4,q/4],
        "coherent_mean_bank_energy_gain_J":q*gap/2,"dephased_mean_bank_energy_gain_J":0.},
        "design":{"each_pulse_area_error_rad":each_area,"each_pulse_detuning_distance":diag,
        "two_edge_imbalance_final_error":imbal,"combined_probability_error":total,
        "coherent_final_read_upper":coherent_upper,"dephased_final_read_lower":dephased_lower,
        "final_population_gap":separation,"threshold":(coherent_upper+dephased_lower)/2,
        "independent_attempts_per_candidate":math.ceil(2*math.log(1/p["independent_shot_failure"])/separation**2),
        "finite_grid_max_coherent_end_excitation":worst_grid_error}}


def stable(obj):
    if isinstance(obj,dict):
        return {k:stable(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [stable(v) for v in obj]
    if isinstance(obj,float):
        return float(format(obj,'.11g'))
    return obj


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(a[key],b[key]) for key in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    if a==0 or b==0:
        return a==b
    return math.isclose(a,b,rel_tol=2e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    r=stable(build(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    path=HERE/"results.json"
    if args.check:
        assert compare(r,json.loads(path.read_text(encoding="utf-8")))
        print("3853 two-link recombination, tag, feedback energy and finite bounds reproduced")
    else:
        path.write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
