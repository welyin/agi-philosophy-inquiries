"""Signed force identifiability, many-body translations and loss sensitivity."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def evaluate(cfg):
    d=cfg["pump_wavelength_nm"]*1e-9/2
    mass=cfg["u_kg_approx"]*cfg["Rb87_mass_approx_u"]
    h=cfg["h_J_s"]
    hz_per_acceleration=mass*d/h
    g=cfg["illustrative_axial_acceleration_m_s2"]*hz_per_acceleration
    plus=cfg["observed_Bloch_frequency_approx_Hz"]
    mag=plus-g
    minus=g-mag
    controls=np.array([[r,s,s*s,1.] for r in (1,-1) for s in (1,-1,0)])
    coef=np.array([g,mag,0.,0.])
    readings=controls@coef
    assert np.linalg.matrix_rank(controls[:3])==3 and np.linalg.matrix_rank(controls)==4
    alt_coef=coef+np.array([100.,0.,0.,-100.])
    assert np.allclose(readings[:3],(controls@alt_coef)[:3])
    assert np.allclose(np.linalg.lstsq(controls,readings,rcond=None)[0],coef)
    # Periodic translation-invariant interaction: shifting one particle changes
    # contact energy; shifting both together does not, even for an exchange-symmetric input.
    n=5
    t=np.roll(np.eye(n),1,axis=0)
    interaction=np.diag([float(i==j) for i in range(n) for j in range(n)])
    tsum=np.kron(t,np.eye(n))+np.kron(np.eye(n),t)
    tall=np.kron(t,t)
    init=np.zeros(n*n);init[0]=1
    csingle=float(np.linalg.norm((interaction@tsum-tsum@interaction)@init))
    call=float(np.linalg.norm(interaction@tall-tall@interaction))
    assert math.isclose(csingle,math.sqrt(2)) and call<1e-12
    times=np.array(cfg["late_probe_times_ms"])*1e-3
    dt=times[1]-times[0]
    losses=1-np.exp(-cfg["paper_example_atom_loss_rate_per_second"]*times)
    vis=cfg["minimum_survivor_phase_visibility"]
    cycles=np.arcsin(losses/((1-losses)*vis))/(2*math.pi)
    instrument=(2*cfg["phase_reconstruction_error_cycles_per_endpoint"]+
                2e-6*cfg["time_tag_error_us_per_endpoint"]*cfg["frequency_magnitude_upper_Hz"])/dt
    survivor_bound=instrument+cfg["mean_force_settling_error_equivalent_Hz"]
    with_loss=survivor_bound+sum(cycles)/dt
    return {"lattice_period_nm":d*1e9,"Hz_per_m_s2":hz_per_acceleration,
        "illustrative_signed_Hz":{"plus":plus,"zero":g,"minus":minus},
        "illustrative_magnetic_Hz":mag,"illustrative_total_acceleration_m_s2":plus/hz_per_acceleration,
        "magnitude_only_alternate_background_Hz":mag,
        "spin_fixed_three_setting_rank":3,"two_orientation_six_setting_rank":4,
        "first_orientation_unobservable_background_shift_Hz":100.0,
        "second_orientation_change_in_that_counterexample_Hz":float(((controls@alt_coef)-readings)[3]),
        "contact_commutator_on_two_bosons_single_sum_for_unit_interaction":csingle,
        "contact_commutator_joint_translation":call,
        "exponential_loss_sensitivity_example":losses.tolist(),
        "max_missing_sample_phase_bias_cycles_at_endpoints":cycles.tolist(),
        "survivor_frequency_error_bound_Hz":survivor_bound,"additional_missing_sample_bound_Hz":float(sum(cycles)/dt),
        "inclusive_sensitivity_bound_Hz":with_loss,
        "even_force_effect_detectable_above_Hz_from_inclusive_comparison":2*with_loss,
        "orientation_pair_gravity_acceleration_sensitivity_bound_m_s2":with_loss/hz_per_acceleration}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    results=evaluate(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8")))
    path=HERE/"independent_results.json"
    if opts.check:
        assert same(results,json.loads(path.read_text(encoding="utf-8")))
        print("3870 independent: signed-force rank, many-body translation, settling and loss sensitivity verified.")
    else:
        path.write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
