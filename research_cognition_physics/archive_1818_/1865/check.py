"""Tolman calibration and conserved heat/work exchange for two actual extracted KG cells."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_bytes())


def close(a,b,tol=3e-10):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)


def clean(data):
    if isinstance(data,dict):
        return {k:clean(v) for k,v in data.items()}
    if isinstance(data,(list,np.ndarray)):
        return [clean(v) for v in data]
    return float(format(float(data),".12g"))


def fermi(beta,gap):
    return 1/(1+math.exp(beta*gap))


def exchange(pa,pb):
    return {"uphill":pa*(1-pb),"downhill":pb*(1-pa),"uphill_minus_downhill":pa-pb}


def run():
    old=runpy.run_path(str(HERE/CFG["static_endpoint"]))
    baseline=old["run"]()
    static=baseline[CFG["endpoint_name"]]
    m=static["intermediate_mass"]
    a,b=tuple(old["CFG"]["radii"][k] for k in ("inner","outer"))
    K=math.sqrt((1-2*m/b)/(1-2*m/a))
    M=old["CFG"]["new_static_fixture"]["total_ADM_mass_length"]
    # Source and receiver lapse, normalized against infinity.
    Na=math.sqrt((1-2*M/b)/(1-2*m/b)*(1-2*m/a))
    Nb=math.sqrt(1-2*M/b)
    close(K,Nb/Na)
    thermal=json.loads((HERE/CFG["thermal_cells"]).read_bytes())
    old_spectrum=runpy.run_path(str(HERE/CFG["local_spectrum"]))["physical_basis"]()
    q=CFG["source_q"]
    dy=2*math.sqrt(2)
    def true_dx(stretch):
        return 2*math.sqrt(1+1/(1+stretch)**2)
    def inverse_dx(energy):
        return 1/math.sqrt((energy/2)**2-1)-1
    dx=true_dx(q)
    gap=dy-dx
    beta=math.log(2.5)/dy
    p=fermi(beta,gap)
    close([dx,dy,beta,p],[thermal["gap_x"],thermal["gap_y"],thermal["beta"],
                          thermal["heat_unit_from_same_field"]["upper_probability"]])
    # Actual active source contains two orthogonal occupied matter directions.
    assert old_spectrum is not None
    gap_b=gap/K
    q_retuned=inverse_dx(dy-gap_b)
    work_a=(K-1)*gap
    work_b=gap-gap_b
    close(work_a,K*work_b)
    p_tol=fermi(K*beta,gap)
    p_local=fermi(beta,gap_b)
    close(p,fermi(K*beta,gap_b))
    G=thermal["finite_weak_selection"]["g"]
    def rabi(shift):
        x=shift/(2*G)
        return math.sin(.5*math.pi*math.sqrt(1+x*x))**2/(1+x*x)
    opt=CFG["desired_single_exchange_probability"]
    detuning=2*G*math.sqrt(1/opt-1)
    exact_pulse_bound=.5*detuning
    close(rabi(0),1)
    max_unchanged=4*G**2/(4*G**2+work_a**2)
    olderr=json.loads((HERE/CFG["old_meter_errors"]).read_bytes())["holdout"]
    err=CFG["new_comparison_half_errors"]
    assert 2*err["local_strain"] < abs(q-q_retuned) < 2*olderr["length_strain_absolute_error"]
    assert 2*err["one_local_KG_line"] < work_b < 2*olderr["spectral_error_per_line_KG_units"]
    # Minimal local relay with a fixed occupation-conserving resonant line:
    # stationary bus frequency matches the two redshifted transition energies.
    loc=np.diag([0.,dy-dx])
    remote=np.diag([0.,K*gap_b])
    eye=np.eye(2)
    h0=np.kron(loc,eye)+np.kron(eye,remote)
    swap=np.eye(4)[[0,2,1,3]]
    close(h0@swap,swap@h0)
    hbad=np.kron(loc,eye)+np.kron(eye,np.diag([0.,K*gap]))
    close(np.linalg.norm(hbad@swap-swap@hbad,2),work_a)
    # 3-level finite work port in inner Killing units. Swaps each eligible
    # one-excitation pair, leaving inaccessible ends untouched.
    weights=np.arange(3)*work_a
    H=(np.diag(hbad)[:,None]+weights).ravel()
    perm=np.arange(12)
    for n in (1,2):
        i,j=2*3+n,1*3+n-1
        perm[i],perm[j]=j,i
    close(H,H[perm])
    close(perm[perm],np.arange(12))
    bill=exchange(p,p_tol)
    close(math.log(bill["uphill"]/bill["downhill"]),beta*work_a)
    prepared=exchange(p,p_local)
    close(math.log(prepared["uphill"]/prepared["downhill"]),beta*(gap_b-gap))
    radar=runpy.run_path(str(HERE/CFG["radar"]))
    old_true,old_lengths,_=radar["lengths"](q,np.array([1.,0.,0.]))
    new_true,new_lengths,_=radar["lengths"](q_retuned,np.array([1.,0.,0.]))
    close(new_true/old_true,[(1+q_retuned)/(1+q),1])
    meter=radar["RADAR"]["SPEC"]
    tolerances=(meter["clock_tick"]*meter["round_trip_speed"]/2
                *np.asarray(radar["SPEC"]["arm_round_trip_multiplicities_x_y"]))
    assert np.all(np.abs(new_true-new_lengths)<=tolerances+1e-13)
    assert np.all(np.abs(old_true-old_lengths)<=tolerances+1e-13)
    old_L=np.array([1+q,1,1])
    new_L=((1+old_L**-2)/K**2-1)**-.5
    probe=np.array(CFG["single_mode_index"])
    def pair(L,n):
        return 2*math.sqrt(1+np.linalg.norm(n/L)**2)
    for d in np.eye(3):
        close(pair(old_L,d),K*pair(new_L,d))
    mixed_slack=(K*pair(new_L,probe))**2-pair(old_L,probe)**2
    close(mixed_slack,4*(1-K**2))
    keep_upper=math.exp(-beta*work_a)
    preparation_success=1-p+p*keep_upper
    close(p*keep_upper/preparation_success,p_tol)
    # This estimate only bounds the effect of a spherical inner mass variation.
    geom_unit=CFG["native_KG_to_geometry_energy"]
    close(geom_unit,old["CFG"]["new_static_fixture"]["geometry_length_per_KG_energy"])
    mu0=static["inner"]["proper"]
    S=CFG["background_scale_sensitivity"]
    slope=2*(1/a-1/b)/(1-(mu0+geom_unit*gap/S)/a)**3
    action=json.loads((HERE/CFG["optional_action"]).read_bytes())["action_length_squared"]
    duration=math.pi/(2*G)
    supply=thermal["heat_unit_from_actual_1857_conditioned_six"]["single_gap_heat_unit_given_actual_two_four_parents"]
    return clean(dict(static=dict(K=K,m=m,local_lapses_at_a_b=[Na,Nb],T_b_over_T_a=1/K,
                                one_grid_energy_KG=gap,probability_per_two_independent_44_preparations=supply**2),
        detuned=dict(work_per_a_to_b_in_inner_units_KG=work_a,
                     work_per_a_to_b_in_outer_units_KG=work_b,
                     work_at_infinity_KG=Na*work_a,maximum_detuned_Rabi_probability=max_unchanged,
                     maximum_residual_detuning_for_99pct_peak_KG=detuning,
                     example_residual_for_fixed_pi_over_2g_KG=exact_pulse_bound,
                     example_achieved_probability=rabi(exact_pulse_bound),
                     pi_over_2g_inner_KG_time=duration,
                     pi_over_2g_optional_1863_geom_time=duration*action/geom_unit),
        retuned=dict(a_strain=q,b_strain=q_retuned,Lx_b_over_Lx_a=(1+q_retuned)/(1+q),
                     independent_roundtrip_xy_before=old_lengths,independent_roundtrip_xy_after=new_lengths,
                     proper_gaps_a_b_KG=[gap,gap_b],bright_level_increase_KG=work_b,
                     mean_local_setting_work_KG_b=(1-p)*work_b,local_setting_work_minmax=[0,work_b],
                     populations_before_after=[p,fermi(K*beta,gap_b)],
                     correct_Tolman_product_exchange=exchange(p,p),
                     both_baths_prepared_at_original_local_beta=prepared),
        assisted=dict(upper_a=p,upper_b_Tolman=p_tol,upper_b_original_local_beta=p,
                      reference_filter_upper_survival=keep_upper,reference_filter_total_survival=preparation_success,
                      equal_local_temperature_exchange=exchange(p,p),
                      tolman_product_exchange=bill,local_unit_b_gain_per_encounter=gap*(p-p_tol),
                      mean_net_work_supplied_in_a_units=work_a*(p-p_tol)),
        independent_spectral_test=dict(vacuum_dark_population_odds_if_original_gibbs=math.exp(-beta*dy),
                     required_vacuum_dark_odds_at_beta_b=math.exp(-K*beta*dy),
                     three_axis_calibrated_lengths_in_old_2pi_units=new_L,
                     mixed_pair_true_inner_energy=pair(old_L,probe),
                     mixed_pair_b_with_three_axis_fit_in_inner_KG=K*pair(new_L,probe),
                     mixed_squared_energy_residual_KG2=mixed_slack,
                     zero_mode_ratio_with_same_mass=K),
        weak_field_control=dict(unperturbed_bar_to_a_scale=S,
              bound_on_K_squared_shift_for_one_spherically_smeared_excitation=slope*geom_unit*gap/S)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    opt=cli.parse_args()
    vals=run()
    path=HERE/"results.json"
    if opt.check:
        if vals!=json.loads(path.read_bytes()):
            raise ValueError("1865 inherited cell or clock predictions changed")
        print("1865 PASS",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(vals,indent=2)+"\n",encoding="utf8")
