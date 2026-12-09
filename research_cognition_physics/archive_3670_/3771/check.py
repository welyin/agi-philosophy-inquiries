"""Gauge-dressed single-electron split and return on one non-reset 430-mode field."""
import argparse
import cmath
import importlib.util
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def load_spectrum():
    spec = importlib.util.spec_from_file_location("bridge_3755",HERE/"../3755/check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.spectrum


def sinc(x):
    return math.sin(x)/x if x else 1.


def calculate(d):
    dev, bridge, impedance = [read(d[k]) for k in ("network","bridge","impedance")]
    h = dev["Planck_Js"]
    kb = dev["Boltzmann_J_per_K"]
    scale = d["one_e_charge_relative_to_original"]**2
    modes = [(f*1e9,scale*u) for f,u in load_spectrum()(dev,bridge["z"],0)[0]]
    t = d["tau_s"]
    gap = d["split_gap_Hz"]
    theta = 2*math.pi*t*d["J_Hz"]
    r1 = math.sinh(theta)-theta
    r2 = 2*theta*r1+r1*r1
    hz_err = dev["frequency_halfwidth_Hz"]
    zratio = max(impedance["absolute_z_interval"])/bridge["z"]
    beta = h/(kb*d["temperature_K"])
    # Uniform for all time differences, including the 200 ns storage interval.
    mu = sum(zratio*u*f/(f-hz_err) for f,u in modes)
    mu_T = sum(zratio*u*f/(f-hz_err)/math.tanh(beta*(f-hz_err)/2) for f,u in modes)
    envelope = math.hypot(2*mu_T,mu)
    gaps = (gap-d["common_gap_halfwidth_Hz"],gap+d["common_gap_halfwidth_Hz"])
    assert 0 < gaps[0]*t < gaps[1]*t < 1
    sinc_low,sinc_high = (sinc(math.pi*x*t)**2 for x in reversed(gaps))
    p_model_min = theta**2*(sinc_low-envelope)-r2
    p_model_max = min(theta**2,theta**2*(sinc_high+envelope)+r2)
    p_joint_min = max(0.,theta**2*(sinc_low-envelope)-r2)**2
    p_joint_max = p_model_max*theta**2
    one = [p_model_min-d["split_rate_absolute_additional_error"],
           p_model_max+d["split_rate_absolute_additional_error"]]
    both = [p_joint_min-d["two_gate_joint_rate_absolute_additional_error"],
            p_joint_max+d["two_gate_joint_rate_absolute_additional_error"]]
    # Central diagnostic only; the certified bound above avoids long-delay
    # high-frequency phase sensitivity and does not assume independent gates.
    nominal_modes = [(f,u,u/math.tanh(beta*f/2)) for f,u in modes]
    def thermal_kernel(delay):
        z = sum(complex(-v*(1-math.cos(2*math.pi*f*delay)),
                        -u*math.sin(2*math.pi*f*delay)) for f,u,v in nominal_modes)
        return cmath.exp(z-2j*math.pi*gap*delay)
    center = t+d["hold_s"]
    def averaged_kernel(c):
        count = 512
        return sum((1-abs(j/count))*thermal_kernel(c+t*j/count)
                   for j in range(1-count,count))/count
    one_c = theta**2*averaged_kernel(0.).real
    double_amplitude = theta**2*abs(averaged_kernel(center))
    assert p_model_min < one_c < p_model_max
    assert p_joint_min <= double_amplitude**2 <= p_joint_max
    dist = d["accepted_sector_reference_inclusive_trace_distance"]
    angle = d["total_local_angle_halfwidth_rad"]
    bad = d["spurious_signed_return_per_all_trigger_max"]
    full_sign = math.cos(angle)-2*dist
    strong = both[0]*full_sign-bad
    null_upper = both[1]*(math.sin(angle)+2*dist)+bad
    # Event-ready split tests involve local readouts only; include erroneous
    # split tags adversarially. Wrong-tag product may have the opposite sign.
    frac = d["spurious_split_assignment_fraction_of_split_flags_max"]
    mermin = 4*((1-frac)*(1-2*dist)-frac)
    n = d["source_repetition_count_per_return_setting"]
    # For score in [-1,+1], nonzero iff joint return or admitted spurious flag.
    # An explicit signed-error budget alone need not bound its unsigned rate.
    illustrative_verified_nonzero_cap = 0.00004
    midpoint_gap = (strong-null_upper)/2
    n_separate = math.ceil(2*(illustrative_verified_nonzero_cap+2*midpoint_gap/3)
                           *math.log(8/d["family_failure_probability"])/midpoint_gap**2)
    sign_risk = 2*math.exp(-n*strong**2/(2*(illustrative_verified_nonzero_cap+2*strong/3)))
    assert mermin > 2*math.sqrt(2) and strong > null_upper > 0
    return {
        "thermal_exponent_sum_u_upper":mu,"thermal_exponent_sum_u_coth_upper":mu_T,
        "uniform_two_point_deviation_bound":envelope, "pulse_area":theta,
        "two_step_operator_norm_remainder":r2,
        "one_way_probability_with_registered_errors":one,
        "same_trial_split_and_return_probability_with_registered_errors":both,
        "conditional_return_probability_after_true_split_conservative":
             [both[0]/one[1],both[1]/one[0]],
        "nominal_numerical_only": {
            "single_gate_leading_probability":one_c,
            "two_gate_squared_trace_amplitude_only":double_amplitude**2
        },
        "on_true_split_Mermin_score_floor_including_faulty_flags":mermin,
        "separable_partition_Mermin_upper":2*math.sqrt(2),
        "all_source_trigger_signed_return_abs_floor_for_00_or_11":strong,
        "all_source_trigger_signed_return_abs_ceiling_for_01_or_10":null_upper,
        "expected_number_true_returns_per_setting_interval":[n*x for x in both],
        "optional_if_unsigned_nonzero_count_rate_verified_at_most":illustrative_verified_nonzero_cap,
        "two_opposite_sign_error_sum_at_registered_exposure_if_cap_verified":sign_risk,
        "sufficient_exposures_per_setting_for_all_four_band_sides_if_cap_verified":n_separate,
        "gate_bias_effective_energy_ueV":h*gap/d["electron_charge_C"]*1e6,
        "sudden_e_Weyl_displacement_mean_energy_ueV":h*sum(f*u for f,u in modes)/d["electron_charge_C"]*1e6,
        "absolute_switch_work_bound_first_gate_J_at_known_initial_charge":
             2*h*d["J_Hz"]*math.sqrt(one[1]*(1-one[1])),
        "absolute_switch_work_bound_return_gate_J_per_true_split":
             2*h*d["J_Hz"]*theta
    }


def convert(x):
    if isinstance(x,list):
        return [convert(v) for v in x]
    if isinstance(x,dict):
        return {k:convert(v) for k,v in x.items()}
    return float(format(x,".11g")) if isinstance(x,float) else x


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    value=convert(calculate(read("inputs.json")))
    out=HERE/"results.json"
    if args.check:
        assert value == read("results.json")
        print("3771: Gauss half-link, nonreset two-pass population bounds and original-partner tests verified.")
    else:
        with out.open("x",encoding="utf-8") as f:
            f.write(json.dumps(value,indent=2,allow_nan=False)+"\n")
