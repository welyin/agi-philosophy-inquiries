"""Half-period subtraction on the original thermal clamp; account for the first meter's kick."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def norm_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


def bayes_error(delta, ground):
    # In units of common s.d. the two means are 0,delta.
    threshold = delta/2 + math.log(ground/(1-ground))/delta
    return ground*norm_cdf(-threshold) + (1-ground)*norm_cdf(threshold-delta)


def compute(c):
    delivery = read(HERE / c["delivery"])
    tag = read(HERE / c["tagged_work"])
    m = read(HERE / c["clamp_timing"])
    force = read(HERE / c["force_calibration"])
    scale = c["active_bit_to_receiver_coupling_scale_m_per_strain"]
    clamp = read(HERE / c["clamp_geometry"])
    assert math.isclose(clamp["ell_m"], scale, rel_tol=1e-10)
    h, hbar = c["h_Js"], c["h_Js"]/(2*math.pi)
    g = h*force["hidden_marker_gap_shift_per_strain_Hz"]/scale
    mass, f, Q = m["mechanical_mass_kg"], m["mechanical_frequency_Hz"], m["mechanical_Q"]
    omega, duration = 2*math.pi*f, 0.5/f
    thermal_var = mass*hbar*omega/(2*math.tanh(hbar*omega/(2*c["kB_J_K"]*c["temperature_K"])))
    ground = tag["hot_ground_tag_probability"]
    ref_w = tag["short_gate_with_locally_flagged_vacuum"]["perfect_tag_nominal_witness_all_emitted"]
    def parameters(quality):
        gamma = omega/(2*quality)
        retention = math.exp(-gamma*duration)
        kick = g*omega*(1+retention)/(omega**2+gamma**2)
        bath_var = thermal_var * (-math.expm1(-2*gamma*duration))
        return retention, kick, bath_var
    retention, J, bath_var = parameters(Q)
    snr = J/math.sqrt(bath_var)
    tv = math.erf(snr / math.sqrt(8))
    # Numerical driven propagator: same force gives endpoint displacement and initial-kick phase.
    time = np.linspace(0, duration, 4097)
    gamma = omega/(2*Q)
    trap = getattr(np,"trapezoid",None)
    if trap is None:
        trap = np.trapz
    exact_check = g*trap(np.sin(omega*time)*np.exp(-gamma*time),time)
    assert abs(exact_check/J-1) < 1e-7
    wrong_floor = (1-ground)*(1-tv)
    ideal_error = bayes_error(snr, ground)
    lo, hi = Q, 1e12
    for _ in range(70):
        mid=math.sqrt(lo*hi)
        _, j, v = parameters(mid)
        if bayes_error(j/math.sqrt(v),ground) > c["target_tag_error"]:
            lo=mid
        else:
            hi=mid
    rows=[]
    for ratio in c["initial_position_imprecision_in_units_J_over_Momega"]:
        r=ratio*J
        read_position=r/(mass*omega)
        random_kick=hbar/(2*read_position)
        vcond=thermal_var*r**2/(thermal_var+r**2)
        residual=bath_var+retention**2*vcond+r*r
        visibility=math.exp(-J**2/(8*r*r))
        excess=random_kick**2/(2*mass)
        rows.append({"r_over_J":ratio,"single_position_imprecision_m":read_position,
                     "pre_read_momentum_noise_kg_m_s":random_kick, "added_energy_over_h_GHz":excess/h/1e9,
                     "single_pair_separation_in_sd":J/math.sqrt(residual),
                     "extra_visibility_when_force_marks_route":visibility,
                     "visibility_ratio_when_force_marks_common_thermal_tag":1.0})
    window=c["switch_calibration_ratio_interval"]
    attenuation=[math.exp(-1/(8*r**2)) for r in window]
    min_delta=c["certified_undisturbed_reference_witness_minimum"]*(1-attenuation[1])
    assert min_delta > 4*c["prospective_error_each_all_trigger_witness"]
    return {"six_cell_inputs": {"mass_kg":mass,"frequency_Hz":f,"Q":Q,"bit_force_N":g,
              "duration_s":duration,"old_hot_arrival_interval":delivery["pulse_rows"][-1]["all_trigger_arrival_interval"]},
            "half_period_readout":{"common_kick_kg_m_s":J,"position_signal_m":J/(mass*omega),
                "initial_thermal_momentum_sd":math.sqrt(thermal_var),"added_bath_momentum_sd":math.sqrt(bath_var),
                "maximum_snr_for_position_pair":snr,"maximum_equal_prior_success":(1+tv)/2,
                "minimum_error_conservative_at_thermal_prior":wrong_floor,"best_error_at_thermal_prior_rounded":ideal_error,
                "optimistic_Q_for_8pct_thermal_tag_error":hi,
                "Q_needed_relative_to_registered_Q":hi/Q,
                "old_perfect_tag_witness":ref_w,"no_data_guess_witness":ref_w*(2*ground-1),
                "maximum_improvement_over_prior_guess_all_triggers":2*ref_w*(1-ground)*tv},
            "position_meter_settings":rows,
            "additional_original_partner_holdout":{"attenuation_range":attenuation,
                "minimum_difference_all_triggers":min_delta,
                "net_separation_after_comparing_two_witness_differences":min_delta-4*c["prospective_error_each_all_trigger_witness"]}}


def rounded(v):
    if isinstance(v, dict):return {k:rounded(x) for k,x in v.items()}
    if isinstance(v, list):return [rounded(x) for x in v]
    if isinstance(v,float):return float(format(v, ".11g"))
    return v


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=rounded(compute(read(HERE/"independent_inputs.json")))
    p=HERE/"independent_results.json"
    if check:
        if read(p)!=result:raise SystemExit("stored independent result differs")
        print("3810 independent half-period mechanics and reference-partner check verified")
    else:
        p.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
