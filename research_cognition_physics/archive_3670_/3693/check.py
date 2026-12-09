"""Same-frame occupancy readout and a two-direction coherence witness."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def calculate():
    cfg=read(HERE/"inputs.json")
    old=read(HERE/cfg["echo_result"])
    therm=read(HERE/cfg["thermal_calibration"])
    nom=read(HERE/cfg["echo"])
    n=cfg["trials_per_setting"]
    f,mu,w=old["branch_force_difference_N"],old["mode_mass_kg"],old["omega_rad_s"]
    tr=cfg["read_drive_duration_s"]
    disp=f*(1-math.cos(w*tr))/(2*mu*w*w)
    threshold=cfg["free_pointer_flag_threshold_m"]
    err=cfg["total_position_error_m"]
    assert disp>cfg["minimum_single_branch_read_displacement_m"]>threshold+2*err
    hbar=nom["h_planck_J_s"]/(2*math.pi)
    var=hbar*old["thermal_coth"]/(2*mu*w)
    prior=old["late_second_pulse"]
    drive=f*f*(1-math.cos(w*tr))/(4*mu*w*w)
    thermal_energy=hbar*w*old["thermal_coth"]/2
    prior_energy=thermal_energy+prior["displacement_energy_J"]/4
    cross_bound=2*math.sqrt(drive*prior_energy)
    # A single persistent gain eigenstate, including pulse-area bias, across all trials.
    block_gain=cfg["example_exchange_gain_spectrum"][1]
    phi=math.pi*block_gain/2
    rng=np.random.default_rng(3693)
    def counts(mean):
        return int(rng.binomial(n,(1+mean)/2))
    def halfdiff(count_pair):
        return (count_pair[0]-count_pair[1])/n
    calibration=[[counts(sign*math.cos(phi)) for _ in range(2)] for sign in (1,-1)]
    cal=max(abs(halfdiff(v)) for v in calibration)
    em=math.sqrt(2*math.log(12/cfg["binary_mean_union_budget"])/n)
    et=-math.expm1(math.log(cfg["three_tail_controls_union_budget"]/3)/n)
    eta=cfg["control_observable_operator_error"]
    eps=cfg["known_product_input_trace_distance"]
    test_results={}
    for key,v in (("closed_echo",1.), ("late_echo",0.)):
        pair=[counts(sign*v*math.sin(phi)) for sign in (1,-1)]
        d=halfdiff(pair)
        lower=max(0.,abs(d)-cal-2*(em+eta+2*et+eps))
        test_results[key]={"positive_meter_counts":pair,"observed_half_difference":d,
                           "lower_twice_odd_coherence":lower,"negativity_lower":max(0.,lower-.5)}
    assert test_results["closed_echo"]["negativity_lower"]>0.4
    assert test_results["late_echo"]["negativity_lower"]==0
    # Calibration with unstratified memory. Conditional signed outcomes are +/-1.
    z=np.array([1.,-1.])
    conditional=np.outer(z,z)
    assert np.allclose(conditional.mean(axis=1),0.) and np.mean(conditional.diagonal())==1.
    return {"round":3693,"read_meter":{"nominal_one_branch_displacement_m":disp,
                "initial_thermal_rms_m":math.sqrt(var),"thermal_bath_temperature_K":therm["bath_temperature_K"],
                "log10_blank_flag_probability_upper":(math.log(2)-((threshold-err)-prior["peak_branch_separation_m"]/2)**2/(2*var))/math.log(10),
                "ideal_benchmark_flag_counts":[0,0,0],"read_drive_energy_J":drive,
                "residual_and_thermal_cross_work_bound_J":cross_bound},
            "control":{"single_pair_exchange_energy_scale_J":hbar*math.pi/(4*cfg["exchange_gate_duration_s"]),
                "worst_observable_drift_bound":(math.pi/2)*max(abs(1-x) for x in cfg["example_exchange_gain_spectrum"])},
            "calibration_counts":calibration,"max_calibration_diagonal_halfgap":cal,
            "individual_signed_mean_halfwidth":em,"blank_zero_flags_probability_upper":et,
            "outcomes":test_results,"hidden_memory_counterexample":{"calibration_means":conditional.mean(axis=1).tolist(),
                                                                      "separable_test_halfdiff":1.}}


def equal(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            equal(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=0)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=calculate()
    if args.check:
        equal(result,read(HERE/"results.json"))
        print("3693 same-frame meter, calibration, statistical and memory tests passed")
    else:
        print(json.dumps(result,indent=2))
