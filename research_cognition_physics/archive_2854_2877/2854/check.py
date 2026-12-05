"""Two finite, boosted weak experiments in the same prepared scalar-wall geometry."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
STAGE=HERE.parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def pion_acceptance(p,gamma,beta):
    pi,mu=p["m_pion_GeV"],p["m_mu_GeV"]
    rest=(pi*pi-mu*mu)/(2*pi)
    dpi=p["proper_energy_eV"]*1e-9/rest
    gp=(dpi+1/dpi)/2
    bp=(dpi-1/dpi)/(dpi+1/dpi)
    wall_gp=(p["doppler"]/dpi+dpi/p["doppler"])/2
    # Exact angular aberration from a spin-zero pion into the coasting laboratory aperture.
    half=math.atan(dpi*math.tan(p["proper_beam_cone_rad"]/2))
    angular=math.sin(half)**2
    early=-math.expm1(-p["pion_decay_window_wall_s"]/(wall_gp*p["pion_lifetime_s"]))
    assert math.isclose(wall_gp,gamma*gp*(1-beta*bp),rel_tol=1e-11)
    assert angular*early>2*p["source_open_fraction_min"]
    return dict(proper_pion_energy_GeV=gp*pi,pion_gamma_in_wall=wall_gp,
                early_decay_fraction=early,angular_fraction=angular,
                joint_ideal_source_fraction=early*angular)


def calculate():
    p=load(HERE/"inputs.json")
    fit=load(STAGE.parent/"archive_1798_1815/1799/results.json")["same_two_tensor_mixed_type_I_and_II"]["delta_minus70"]
    _,A,s12,s23=fit["low_ratio_A13_solar_atmospheric"]
    s13=(1-math.sqrt(1-A))/2
    term=2*math.sqrt(s12*(1-s12)*s23*(1-s23)*s13)*math.cos(math.radians(fit["low"]["delta_deg"]))
    w=np.array([s12*(1-s23)+(1-s12)*s23*s13+term,(1-s12)*(1-s23)+s12*s23*s13-term,s23*(1-s13)])
    m=np.asarray(fit["low"]["masses_eV"])
    dm=(m-m[0])*(m+m[0])
    r=load(STAGE/"../archive_2824_2842/2830/results.json")["minimum_worst_majorana_fraction"]
    assert math.isclose(r,p["r"],rel_tol=1e-10) and math.isclose(sum(w),1)
    k=load(STAGE/"../archive_2824_2842/2840/inputs.json")["wall_inverse_length_eV"]
    old=load(STAGE/"../archive_2843_2853/2845/inputs.json")
    D=p["doppler"]; gamma=(D+1/D)/2
    beta=(D-1/D)/(D+1/D)
    E=p["proper_energy_eV"]; Ew=E/D
    Lrest=p["baseline_factor"]*load(STAGE/"../archive_2824_2842/2825/results.json")["runs"]["1"]["common_baseline_km"]*1000
    Lwall=Lrest/D; wall_t=Lwall/299792458; Rc=p["hbar_c_eVm"]/k
    # A Lorentz transform of two distinct clock events, and a separate equal-wall-time separation.
    assert math.isclose(gamma*(1+beta)*Lwall,Lrest,rel_tol=1e-12)
    clock=dict(rest_event_separation_m=Lrest,wall_ray_m=Lwall,wall_flight_s=wall_t,
               wall_simultaneous_initial_terminals_m=Lrest/gamma,each_terminal_elapsed_proper_s=wall_t/gamma,
               receiver_frame_energy_eV=E,wall_energy_eV=Ew,source_detector_gamma=gamma)
    old_time=old["max_polar_exposure_over_Rc"]/k
    short_bound=old_time*r*r*dm[-1]/(4*E)
    n_eff=p["source_open_fraction_min"]*p["target_tag_given_incident_min"]*p["pion_per_window_per_wall"]
    delta=p["one_statistics_failure"]
    # An unsigned background control bounds raw fluctuations independently of signed bias.
    variance_budget=1+p["raw_false_trigger_over_null_exposure_upper"]
    stat=math.sqrt(2*variance_budget*math.log(2/delta)/n_eff)+4*math.log(2/delta)/(3*n_eff)
    phase=dm*Lrest/(2*E*p["hbar_c_eVm"])
    du=p["u_tolerance"]
    phase_excursion=phase[-1]*(p["exposure_ratio_relative_error"]*(1+r*r*du)+r*r*du)
    dirac=(m[-1]/(Ew*.99))*(1+r+0.11)+1e-8
    flavor_budget=phase_excursion/2+dirac+p["integrated_noncommon_hamiltonian_norm"]+p["flavor_source_read_abs_error"]
    def value(u):
        return float(abs(np.dot(w,np.exp(-1j*phase*(1-r*r+r*r*u))))**2)
    u=[1/(1+math.exp(-2*(x-5))) for x in p["positions"]]
    probs=[value(s) for s in u]
    records={}
    for hist in load(STAGE/"../archive_2787_2802/2795/results.json")["cases"]:
        gain=1-2*hist["flag"]
        R=p["relative_normalization_error"]
        half=(gain*flavor_budget+stat+p["thermal_gain_readout_absolute_error"]
              +p["thermal_false_subtraction_after_normalization"]+R)/(1-R)
        bands=[[gain*v-half,gain*v+half] for v in probs]
        contrast=[gain*(probs[1]-probs[0])-2*half,gain*(probs[1]-probs[0])+2*half]
        records[hist["history"]]=dict(gain=gain,bands=bands,halfwidth=half,
                                      observed_contrast=contrast,flat_candidate_contrast=[-2*half,2*half],
                                      gap_to_flat_contrast=contrast[0]-2*half)
        assert contrast[0]>0
    assert all(row["gap_to_flat_contrast"]>0 for row in records.values())
    angular=2*math.atan(D*math.tan(p["proper_beam_cone_rad"]/2))
    assert Lwall*math.tan(angular)<p["target_radius_m"]-1
    target_prob=-math.expm1(-p["target_column_g_cm2"]*6.02214076e23*p["weak_per_nucleon_cm2"])
    assert target_prob*p["cc_and_track_efficiency_min"]>p["target_tag_given_incident_min"]
    src=pion_acceptance(p,gamma,beta)
    mu_threshold=((p["m_mu_GeV"]+p["m_p_GeV"])**2-p["m_n_GeV"]**2)/(2*p["m_n_GeV"])
    det_kg=math.pi*p["target_radius_m"]**2*p["target_length_m"]*p["target_density_kg_m3"]
    target_all=2*p["instrument_copies_per_wall"]*det_kg*gamma*p["kg_GeV"]
    pion_all=2*p["pion_per_window_per_wall"]*p["entire_pion_preparation_energy_wall_GeV_per_pion_upper"]
    budget=p["old_complete_gear_reserved_GeV"]+target_all+pion_all+p["extra_nonbeam_reserve_GeV"]
    assert budget<p["meter_cap_GeV"]
    causal=(p["local_polar_time_over_wall_time_max"]*wall_t*299792458+p["tube_radial_halfwidth_m"])/Rc
    assert causal<.01
    slope=2/(3*math.sqrt(3))
    conformal_time=4*Lwall/Rc
    df=(1+6*slope)*causal/4+250*conformal_time**2+slope*p["tube_radial_halfwidth_m"]/Rc
    derived_u_budget=(2+df)*df
    assert derived_u_budget<p["u_tolerance"]
    return dict(muon_weights=w.tolist(),mass_square_differences_eV2=dm.tolist(),u_stations=u,
                normal_muon_survival=probs,flat_interior_at_both=value(.5),short_original_static_upper=short_bound,
                fixed_common_material_clock=clock,wall_radius_m=Rc,causal_radial_buffer_used_Rc=causal,
                derived_clean_tube_u_drift_bound=derived_u_budget,
                source=src,muon_threshold_free_neutron_GeV=mu_threshold,
                conditional_target_interaction_probability=target_prob,wall_cone_rad=angular,
                max_transverse_shift_m=Lwall*math.tan(angular),effective_null_exposures_per_wall=n_eff,
                statistical_halfwidth_per_wall=stat,flavor_probability_halfwidth=flavor_budget,
                signed_thermal_records=records,target_energy_wall_GeV=target_all,
                all_pion_work_energy_cap_GeV=pion_all,total_shared_reserved_GeV=budget,
                remaining_shared_GeV=p["meter_cap_GeV"]-budget)


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-11,abs_tol=1e-17)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=calculate()
    if args.check:
        assert same(data,load(HERE/"results.json"))
        print("2854 PASS")
    else:
        (HERE/"results.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")

