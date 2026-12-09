"""Finite quantum source with site-dependent tunneling, thermal and real energy receipts."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def jx(j):
    m=np.arange(-j,j)
    hop=np.sqrt((j-m)*(j+m+1))/2
    return np.diag(hop,1)+np.diag(hop,-1)


def material(phi,v):
    j=jx(2).astype(complex)
    u=np.diag(np.exp(1j*phi*np.arange(-2,3)))
    result=np.kron(np.eye(3),j)+v*np.kron(jx(1),np.eye(5))
    result[5:10,5:10]=u@j@u.conj().T
    return result


def setup(cfg,k):
    phi,v,b=(cfg["conditional_middle_row_phase"],cfg["vertical_coupling"],cfg["tunneling_amplitude"])
    mat=material(phi,v)
    d=np.diag(np.tile(np.exp(1j*k*np.arange(-2,3)),3))
    active=np.block([[mat,b*d],[b*d.conj().T,mat.conj()]])
    bare_orbit=np.kron(np.eye(2),material(0,v))
    src=np.kron([[0,b],[b,0]],np.eye(15))
    return active,bare_orbit,src


def thermal(e,beta):
    logw=-beta*(e-np.min(e))
    weights=np.exp(logw)
    q=weights/sum(weights)
    u=float(q@e)
    var=float(q@((e-u)**2))
    return dict(beta=beta,Z=float(weights.sum()*np.exp(-beta*np.min(e))),energy=u,
                heat_capacity=beta**2*var,variance=var)


def row(cfg,k):
    active,orb,src=setup(cfg,k)
    b=cfg["tunneling_amplitude"]
    levels,vec=np.linalg.eigh(active)
    psi=np.zeros(30,dtype=complex)
    psi[7],psi[22]=1/math.sqrt(2),-1/math.sqrt(2)
    p=vec.conj().T@psi
    final=vec@(np.exp(-1j*levels*cfg["proper_exposure"])*p)
    probe=float(np.linalg.norm((final[:15]+final[15:])/math.sqrt(2))**2)
    orbital=float(np.vdot(final,orb@final).real)
    src_final=float(np.vdot(final,src@final).real)
    switch_on=float(np.vdot(psi,(active-orb-src)@psi).real)
    switch_off=float(np.vdot(final,(orb+src-active)@final).real)
    budget=2*b*probe+orbital
    assert abs(switch_on)<1e-14 and abs(budget-switch_on-switch_off)<1e-14
    assert abs(src_final-(-b+2*b*probe))<2e-14
    # An actual equal-gap battery phase-correct SWAP is unitary and commutes with the
    # sum of the *decoupled* source and battery free energies. Ground battery at launch.
    swap=np.eye(4)[[0,2,1,3]]
    h0=np.diag([0,2*b,2*b,4*b])
    assert np.linalg.norm(swap@h0-h0@swap)<1e-15
    ref=active[:15,:15]
    other=active[15:,15:]
    htrace=float(np.sum(levels**4))
    tr2=np.trace(ref@ref+other@other).real
    common=np.trace(np.linalg.matrix_power(ref,4)+np.linalg.matrix_power(other,4)).real+4*b*b*tr2+30*b**4
    d=active[:15,15:]/b
    with_flux=float(common+4*b*b*np.trace(ref@d@other@d.conj().T).real)
    assert abs(htrace-with_flux)<3e-12
    thermostats=[thermal(levels,beta) for beta in cfg["hot_cold_inverse_temperatures"]]
    return dict(kappa=k,mixed_outer_quadratures=[(1+math.cos(k))/2,(1+math.sin(k))/2],
                trace_powers_1_to_4=[float(sum(levels**n)) for n in range(1,5)],
                energy_ticket_probability=probe,battery_mean_energy=2*b*probe,
                residual_material_orbital_energy=orbital,mean_switch_on=switch_on,mean_switch_off=switch_off,
                ground_and_top=[float(levels[0]),float(levels[-1])],
                collision_thermal_states=thermostats,
                heat_to_cold_copy=thermostats[0]["energy"]-thermostats[1]["energy"])


def make():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    old=json.loads((HERE/cfg["frozen_source_material"]).read_text(encoding="utf8"))
    phi,b=cfg["conditional_middle_row_phase"],cfg["tunneling_amplitude"]
    assert phi==old["oriented_loop_phase"] and cfg["vertical_coupling"] in old["vertical_frequencies"]
    a,c=[row(cfg,k) for k in cfg["station_phase_slopes"]]
    k=c["kappa"]
    expected=40*b*b*(2*(math.cos(k)-1)+math.cos(2*phi-k)-math.cos(2*phi))
    trdiff=np.array(c["trace_powers_1_to_4"])-np.array(a["trace_powers_1_to_4"])
    np.testing.assert_allclose(trdiff,[0,0,0,expected],atol=3e-12,rtol=0)
    pk=cfg["mixed_loop_quadrature_probability_halfwidth_each"]
    phase_error=math.asin(2*math.sqrt(2)*pk)
    assert phase_error<cfg["mixed_loop_angle_error_max"]
    dh=(2*old["independent_one_loop_phase_error"]+2*b*cfg["mixed_loop_angle_error_max"]
        +cfg["source_free_energy_error_in_b"]+cfg["other_joint_generator_error"])
    hnorm=2+cfg["vertical_coupling"]+b
    dtime=cfg["clock_error"]; n=cfg["independent_shots_per_heldout_layout"]
    dp=(2*cfg["proper_exposure"]*dh+2*(hnorm+dh)*dtime
        +cfg["launch_occupation_error"]+cfg["switch_swap_and_terminal_event_error"])
    sampled=math.sqrt(math.log(2*2/cfg["joint_shot_failure"])/(2*n))
    half=dp+sampled
    energy_error=2*b*half+2*cfg["source_free_energy_error_in_b"]+cfg["work_meter_net_energy_error"]
    def thermal_energy_error(beta):
        db=cfg["inverse_temperature_error"]
        # Compare eigenvalue sequences, then the classical Boltzmann weights.
        distribution_change=.5*math.expm1(2*(beta+db)*dh)
        return (dh+2*hnorm*distribution_change+db*hnorm**2
                +2*(hnorm+dh)*cfg["thermal_trace_distance_each"])
    thermal_half=sum(thermal_energy_error(beta) for beta in cfg["hot_cold_inverse_temperatures"])
    thermal_half+=cfg["thermal_calorimetric_additive_error"]
    pdiff=c["energy_ticket_probability"]-a["energy_ticket_probability"]
    udiff=c["heat_to_cold_copy"]-a["heat_to_cold_copy"]
    assert abs(pdiff)>2*half
    return dict(layouts=[a,c],fourth_trace_change=expected,
                terminal_probability_change=pdiff,calorimetric_heat_change=udiff,
                bounds=dict(calibration_source_angle=phase_error,
                    joint_quadrature_shots_each_if_entire_error_is_statistical=
                        math.ceil(math.log(4/cfg["mixed_loop_calibration_failure"])/(2*pk**2)),
                    effective_H_error=dh,terminal_instrument_and_control=dp,
                    terminal_sampling=sampled,one_layout_probability_halfwidth=half,
                    separate_battery_mean_read_abs_error=energy_error,
                    one_layout_heat_halfwidth=thermal_half,
                    independent_thermal_intervals_disjoint=bool(abs(udiff)>2*thermal_half)))


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,bool):
        return a==b
    return math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-11)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    cfg=cli.parse_args()
    data=make()
    path=HERE/"results.json"
    if cfg.check:
        assert close(data,json.loads(path.read_text(encoding="utf8")))
        print("PASS: mixed source loops, trace, two finite-energy tickets, closure and Gibbs ensembles")
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
