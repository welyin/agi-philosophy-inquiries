"""Finite-window clock line test on a two-body material in a static vacuum tide."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def overlaps_and_gap(tide, omega):
    eigenvalues = np.linalg.eigvalsh(tide)
    w0, w1 = np.sqrt(np.square(omega)[:, None]+eigenvalues)
    # Subtract flat values after rationalizing each square root.
    shift = .5*sum(eigenvalues*(1/(w1+omega[1]) - 1/(w0+omega[0])))
    ground_weight = float(np.prod(2*np.sqrt(w0*w1)/(w0+w1)))
    return eigenvalues, float(shift), ground_weight


def response(shift, weight, cfg):
    t, area, x = cfg["hold_time"], cfg["pulse_area"], cfg["dimensionless_half_detuning"]
    return [float(area**2*weight*np.sinc((shift*t/2-sign*x)/math.pi)**2)
            for sign in (1, -1)]


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    prior = json.loads((HERE/cfg["previous_clock_contract"]).read_text(encoding="utf8"))
    assert "tidal_coefficient_examples" in prior
    omega = np.array(cfg["omega"])
    limit, mu = cfg["field_limit"], cfg["reduced_mass"]
    coefficient = float((omega[0]**-3-omega[1]**-3)/16)
    angle = cfg["heldout_rotation_radians"]
    c,s = math.cos(angle), math.sin(angle)
    rot = np.array([[c,-s,0],[s,c,0],[0,0,1]])
    cases = {"flat": np.zeros((3,3)), "A": np.diag(cfg["training_eigenvalues"]),
             "B": rot@np.diag(cfg["heldout_eigenvalues"])@rot.T}
    rows = {}
    for name, tide in cases.items():
        ev, shift, weight = overlaps_and_gap(tide, omega)
        assert max(abs(ev)) <= limit and abs(sum(ev)) < 1e-14
        second = coefficient*sum(ev**2)
        third = (omega[1]**-5-omega[0]**-5)*sum(ev**3)/32
        bound2 = sum(abs(ev)**3)*sum((omega**2-limit)**(-2.5))/32
        bound3 = 5*sum(ev**4)*sum((omega**2-limit)**(-3.5))/256
        assert abs(shift-second) <= bound2 + 1e-16
        assert abs(shift-second-third) <= bound3 + 1e-16
        rows[name] = {"tensor":tide.tolist(),"shift":shift,"transition":cfg["flat_carrier"]+shift,
            "mass_quadrupole_quadratic_shift":second,"cubic_correction":third,
            "quadratic_absolute_remainder":bound2,"cubic_absolute_remainder":bound3,
            "selected_ground_line_weight":weight,"joint_probabilities_leading":response(shift,weight,cfg)}
        lower_modes=np.sqrt(omega[0]**2+ev)
        rows[name]["sudden_flat_ground_excess_to_remove"] = float((3*omega[0]-sum(lower_modes))/2)
        rows[name]["conditional_ground_preparation_failure_bound"] = float(
            sum(np.exp(-cfg["conditional_preparation_bath_inverse_temperature"]*lower_modes)))
    b=rows["B"]
    equal=response(0,b["selected_ground_line_weight"],cfg)
    area, t = cfg["pulse_area"], cfg["hold_time"]
    domega, de = cfg["omega_error"], cfg["tidal_operator_norm_error"]
    low=omega-domega
    # Lipschitz controls along the whole interval; Weyl bound pairs ordered eigenvalues.
    freq_mins=np.sqrt(low**2-limit)
    normalized_ratio=np.maximum((omega+domega)/freq_mins-1,1-low/np.sqrt((omega+domega)**2+limit))
    gap_error=(.75*np.sum(1/freq_mins)*de + 1.5*sum(normalized_ratio)*domega+
               cfg["flat_carrier_error"]+cfg["other_frequency_model_error"]+cfg["independent_lo_error"])
    ua=float(sum(np.array(cfg["training_eigenvalues"])**2))
    ub=float(sum(np.array(cfg["heldout_eigenvalues"])**2))
    extra=-b["shift"]/ub
    du=6*limit*de+3*de**2
    contact_error=max(abs(extra),abs(extra/(ub-ua))*(abs(2*ub-ua)+du))*du
    logweight_error=.75*sum((2*(omega+domega)*domega+de)/freq_mins**2)
    maxarea=area+cfg["pulse_area_error"]
    dyson_tail=math.sinh(maxarea)-maxarea
    raw_error=dyson_tail*(2*maxarea+dyson_tail)
    one_error=(raw_error+maxarea**2*(t*gap_error/2+math.expm1(logweight_error))+
               2*maxarea*cfg["pulse_area_error"]+cfg["single_probability_instrument_bias"]+
               cfg["single_probability_sampling_error"])
    delta=b["joint_probabilities_leading"][0]-b["joint_probabilities_leading"][1]
    counter_error=one_error+maxarea**2*t/2*contact_error
    assert delta > 2*(one_error+counter_error)
    # Any area-bounded pulse has exact state-flip probability <= sinh(area)^2.
    pmax=math.sinh(maxarea)**2+cfg["single_probability_instrument_bias"]
    eps=cfg["single_probability_sampling_error"]
    n=math.ceil((2*pmax+2*eps/3)*math.log(8/cfg["family_failure"])/eps**2)
    mass_total=4*mu # equal constituent masses 2 mu
    sc=cfg["center_initial_packet_std"]
    growth=math.sqrt(limit)
    center_sigma=math.hypot(sc*math.cosh(growth*t),
                   math.sinh(growth*t)/(2*mass_total*sc*growth))
    rel_sigma=math.sqrt(1/(2*mu*min(freq_mins)))
    assert center_sigma < .01
    return {"ell3_delta_lambda_e":coefficient,"rows":rows,
            "frequency_total_error_bound":gap_error,"overlap_log_error_bound":logweight_error,
            "probability_Dyson_error":raw_error,"total_single_probability_error":one_error,
            "heldout_plus_minus_difference_interval":[delta-2*one_error,delta+2*one_error],
            "countermodel_extra_frequency_error":contact_error,
            "countermodel_heldout_interval":[-2*counter_error,2*counter_error],
            "countermodel_probability_centres":equal,"single_contact_delta_coefficient":extra,
            "contact_trE2_times_trE2_minus_A_that_keeps_A":extra/(ub-ua),
            "shots_per_setting_Bernstein_four_settings":n,
            "unconfined_center_packet_sigma_upper_at_T":center_sigma,
            "relative_ground_packet_coordinate_sigma_upper":rel_sigma,
            "base_ground_relative_velocity_rms_bound":math.sqrt(1.5*math.sqrt(max(omega)**2+limit)/mu)}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-11,abs_tol=2e-18)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    r=calculate()
    out=HERE/"results.json"
    if p.parse_args().check:
        assert same(r,json.loads(out.read_text(encoding="utf8")))
        print("2917 finite two-body clock, curvature and readout checks passed")
    else:
        out.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n",encoding="utf8")
