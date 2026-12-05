"""Recompute bound-state overlaps, finite gate error and a heated singlet preparation."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_bytes())


def displacement_element(m,n,d):
    low,high=min(m,n),max(m,n)
    a=high-low
    polynomial=sum((-d*d)**j*math.comb(high,low-j)/math.factorial(j) for j in range(low+1))
    power=d if m>=n else -d
    return math.exp(-d*d/2)*math.sqrt(math.factorial(low)/math.factorial(high))*power**a*polynomial


def reduced_matrices(energies, dimension, delta, bare, d):
    D=np.array([[displacement_element(i,j,d) for j in range(dimension)] for i in range(dimension)])
    E=np.diag(energies)
    O=np.zeros_like(E)
    return np.block([[E,bare*D,O],[bare*D.T,E+delta*np.eye(dimension),bare*D.T],[O,bare*D,E]])


def run():
    cfg=read("inputs.json")
    fit=read(cfg["threshold_results"])["threshold_rows"][cfg["threshold_field"]][cfg["threshold_radius"]][cfg["threshold_mass_fraction"]]
    geom=read(cfg["geometry_inputs"])
    old=read(cfg["four_slot_role_inputs"])
    prior=read(cfg["former_portal"])
    count,n=old["slots"],old["half_cycles"]
    y=geom["joint_portal_y"]
    bare,d,omega=(cfg[key] for key in ("bare_color_singlet_port_form_factor_GeV",
        "dimensionless_relative_displacement","binding_gap_GeV"))
    band=[bare*displacement_element(i,i,d) for i in range(4)]
    h=y*band[0]
    T=math.pi*math.sqrt(2*n-1)/(math.sqrt(2)*h)
    delta=2*math.sqrt(2)*h*(n-1)/math.sqrt(2*n-1)
    v=abs(delta)+math.sqrt(2)*y*bare
    # Integration by parts uses the gap of Q H Q relative to n*omega.
    band_error=2*(1+T*v)**2*v/(omega-v)
    open_error=count*T*prior["total_open_width_upper_in_single_channel_units"]*y*y*fit["Mc"]/(16*math.pi)
    p1=cfg["independent_one_excitation_preparation_probability"]
    mixed_success=(1-p1+p1*band_error**2)**count+open_error
    prep=cfg["additional_preparation_error_allowance"]
    threshold=-math.expm1(math.log1p(-prep)/count)
    temperature_max=omega/(-math.log(threshold))
    m=16
    tm=T*h
    # At physical omega/h the spectrum is too ill-conditioned for double precision.
    # An easier finite gap checks the coherent transition and the zero on the n=1 line.
    stress_H=reduced_matrices(np.arange(m)*cfg["comparison_stress_test_gap_over_target_h"],
                              m,delta/h,y*bare/h,d)
    energy,U=np.linalg.eigh(stress_H)
    stress={}
    for k in (0,1):
        out={}
        for label,t in (("half",tm/2),("full",tm)):
            state=U@(np.exp(-1j*energy*t)*U[k,:].conj())
            out[label]=float(np.vdot(state[2*m:],state[2*m:]).real)
        stress[str(k)]=out
    init=lambda j: [displacement_element(i,j,d)**2 for i in range(6)]
    assert abs(band[0]-1)<1.e-15 and abs(band[1])<1.e-15
    assert count*band_error<1.e-11 and open_error<2.e-9 and mixed_success<.961
    assert stress["0"]["full"]>.99999 and stress["1"]["full"]<1.e-5
    shuttle=math.pi/(2*cfg["parallel_color_covariant_shuttle_GeV"])*prior["hbar_GeV_s"]
    light_seconds=cfg["arm_length_fm"]*1.e-15/299792458.
    assert shuttle>light_seconds and T*prior["hbar_GeV_s"]+2*shuttle<.003315
    return dict(Mc_GeV=fit["Mc"],star_fundamental_flux_energy_GeV=count*cfg["links_per_arm"]*
                cfg["electric_scale_per_Casimir_per_link_GeV"]*4/3,
                one_parallel_color_shuttle_s=shuttle,arm_light_time_s=light_seconds,
                loaded_gate_and_return_time_s=T*prior["hbar_GeV_s"]+2*shuttle,
                form_factors_GeV=band,first_six_line_fractions_from_ground=init(0),
                first_six_line_fractions_from_first_excited=init(1),proper_time_s=T*prior["hbar_GeV_s"],
                per_slot_norm_error_finite_gap=band_error,four_slot_norm_error_finite_gap=count*band_error,
                registered_four_slot_open_error=open_error,
                ground_state_full_ticket_lower=1-open_error-count*band_error,
                excited_slot_full_ticket_upper_closed=band_error**2,
                one_percent_mixture_four_ticket_upper=mixed_success,
                preparation_threshold_excited_weight=threshold,
                thermal_temperature_ceiling_for_preparation_allowance_GeV=temperature_max,
                per_slot_unaccounted_differential_energy_for_extra_0p001_GeV=.001/(count*T),
                finite_rescaled_validation=stress)


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1.e-23,rel_tol=5.e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    if args.write:
        with (HERE/"results.json").open("x",encoding="utf8") as fp:
            fp.write(json.dumps(result,indent=2)+"\n")
    if args.check or not args.write:
        assert same(result,read("results.json"))
    print(json.dumps(result,indent=2))
