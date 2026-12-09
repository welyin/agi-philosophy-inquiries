"""Original two-rail instrument with a finite-sensitivity total-charge pointer."""
import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

BASE = Path(__file__).resolve().parent


def load(name):
    return json.loads((BASE/name).read_text(encoding="utf-8"))


def calculate():
    cfg = load("receiver_inputs.json")
    device = load(cfg["transport"])
    mass = load(cfg["mechanical_device"])
    assert math.isclose(cfg["pulse_ps"]*1e-12, load(cfg["transport_spec"])["pulse_duration_s"],rel_tol=1e-12)
    low, high = device["pulse_rows"][-1]["all_trigger_arrival_interval"]
    old_witness = device["hot_holdouts"][-1]["hot_witness_interval_with_all_listed_systematics"][0]
    strength = cfg["signal_over_sigma"]
    mismatch = cfg["rail_relative_mismatch"]
    separation = strength*(1-mismatch)
    threshold = separation/2
    tail = lambda t: math.erfc(t/math.sqrt(2))/2
    error = tail(threshold)
    overlap = math.exp(-.5*(strength*mismatch)**2)
    scale = cfg["relative_comparison_scale"]
    minimum_strength = 2*NormalDist().inv_cdf(1-scale*low)/(1-mismatch)
    witness_at_limit = 1-(old_witness-3*scale*low)/high
    maximum_strength = math.sqrt(-2*math.log(witness_at_limit))/mismatch
    max_current = cfg["e_C"]*cfg["charge_in_e"]/(cfg["pulse_ps"]*1e-12)
    mass_current = mass["half_mass_amp_mA_at_one_kg"]*.001
    ref = cfg["collector_example"]
    cap = ref["capacitance_pF"]*1e-12
    voltage = ref["to_V"]
    charge = cfg["charge_in_e"]*cfg["e_C"]
    ag = load(cfg["field_scale"])
    charge_required = cap * (voltage-ref["from_V"])
    final_step = charge*voltage + charge**2/(2*cap)
    stored = .5*cap*(voltage**2-ref["from_V"]**2)
    def zero_error_runs(rate):
        return math.ceil(math.log(cfg["blank_trials_failure_risk"])/math.log1p(-rate))
    assert minimum_strength < strength < maximum_strength
    assert error/low < scale
    return {
        "conditional_on_same_total_charge_instrument":True,
        "blank_false_click_and_weak_rail_miss_each":error,
        "strong_rail_miss":tail(strength*(1+mismatch)-threshold),
        "relative_bias_bound_all_trigger_count":error/low,
        "minimal_pointer_rail_overlap":overlap,
        "old_witness_lower_per_attempt":old_witness,
        "weak_witness_lower_with_nonselective_pointer_and_score_error":
            old_witness-high*(1-overlap)-3*error,
        "sufficient_strength_interval_at_the_registered_relative_budget":[minimum_strength,maximum_strength],
        "independent_zero_false_blank_count_to_bound_error_at_budget":zero_error_runs(scale*low),
        "independent_zero_false_blank_count_to_bound_model_rate":zero_error_runs(error),
        "perfect_one_packet_ceiling_nA":max_current*1e9,
        "hot_ideal_serial_mean_current_pA": [max_current*low*1e12,max_current*high*1e12],
        "minimum_gain_or_parallel_lanes_at_upper_mean":math.ceil(mass_current/(max_current*high)),
        "mechanical_current_amp_mA":mass_current*1e3,
        "illustrative_collector_charge_packets":charge_required/charge,
        "collector_time_s_if_stationary_fastest_rate":[
            charge_required/(max_current*high),charge_required/(max_current*low)],
        "collector_stored_energy_pJ":stored*1e12,
        "next_charge_work_at_end_eV":final_step/cfg["e_C"],
        "next_charge_work_in_input_hf0":final_step/(ag["Planck_Js"]*ag["f0_Hz"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    verify = p.parse_args().check
    out = calculate()
    target = BASE/"receiver_results.json"
    if verify:
        saved = json.loads(target.read_text(encoding="utf8"))
        for key, value in out.items():
            other = saved[key]
            if isinstance(value, list):
                assert len(value) == len(other) and all(math.isclose(a,b,rel_tol=1e-10) for a,b in zip(value,other))
            else:
                assert math.isclose(value,other,rel_tol=1e-10)
        print("same-device pointer discrimination, disturbance and signed current budget checked")
    else:
        if target.exists():
            raise FileExistsError(target)
        target.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
