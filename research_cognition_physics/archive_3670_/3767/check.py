"""Re-use the 430-mode spectral measure and propagate a finite charging bias."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))


def old_pulse():
    spec = importlib.util.spec_from_file_location("pulse3758", ROOT/"../3758/check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def kl_binary(p, q):
    return p*math.log(p/q) + (1-p)*math.log1p((q-p)/(1-q))


def downward_binomial_cdf(maximum, trials, chance):
    term = math.exp(trials*math.log1p(-chance))
    total = term
    for j in range(maximum):
        term *= (trials-j)/(j+1) * chance/(1-chance)
        total += term
    return total


def calculate(d):
    pulse = old_pulse()
    bridge = pulse.previous()
    origin, old_spec, old_results, pointer = [read(d[key]) for key in (
        "bridge", "base_pulse", "base_results", "pointer")]
    network = pulse.read(old_spec["network"])
    old_phase = pulse.read(old_spec["interference"])
    phase_cal = old_results["hot_holdouts"][1]
    hot = old_phase["thermal_rows"][1]
    t_s = old_spec["pulse_duration_s"]
    t_ns = t_s*1e9
    area = 2*math.pi*t_s*old_spec["pulse_J_Hz"]
    remainder = math.sinh(area)-area
    dyson = 2*area*remainder + remainder**2
    z = origin["z"]
    zr = max(abs(x-z) for x in old_phase["absolute_z_interval"])/z
    h, k, temp = (d["h_Js"], d["kB_J_K"], d["temperature_K"])
    q = d["e_C"]*d["pair_charge_e"]
    cap = d["capacitance_F"]
    n = d["holdout_occupation"]
    step = q*q/(cap*h)
    delta = d["total_residual_detuning_in_either_arm_Hz"]
    base_gap = origin["total_pinned_gap_Hz"]
    offset_error = area**2*2*math.pi*t_s*delta/3
    state_e = d["conditional_full_preparation_added_trace_distance"]
    extract_e = d["conditional_extraction_reference_trace_distance"]
    miss = pointer["blank_false_click_and_weak_rail_miss_each"]
    visibility = pointer["minimal_pointer_rail_overlap"]
    min_mark = phase_cal["hot_trace_real_interval"][0]
    phase_e = old_spec["clock_and_phase_analysis_max_abs_error_rad"]
    min_mark = min_mark*math.cos(phase_e) - old_spec["common_complex_component_halfwidth"]*math.sin(phase_e)
    v_min = hot["V_interval_from_cold_calibration"][0]
    modes = [bridge.spectrum(network,z,loop)[0] for loop in (0,1)]
    rows = {}
    for label, hz in (("compensated",base_gap),("fixed_first_bias",base_gap+n*step)):
        rails, numerical = [], []
        for spectral_measure in modes:
            value, error = pulse.rectangular(spectral_measure, h*1e9/(k*temp),
                                             hz*1e-9,t_ns,zr)
            rails.append(area**2 * value)
            numerical.append(area**2 * error)
        center = sum(rails)/2
        band = sum(numerical)/2 + dyson + offset_error
        p_lo, p_hi = max(0.,center-band-state_e), min(1.,center+band+state_e)
        score_ideal = max(0., rails[0]-numerical[0]-offset_error)*v_min*min_mark - dyson
        score_lower = (score_ideal - old_spec["total_nonstatistical_transport_witness_halfwidth_additional"]
                       - p_hi*(1-visibility) - 3*miss - 2*extract_e*p_hi - 2*state_e)
        # Turning the bridge on costs zero on a certified one-source-sector input.
        # At turn-off, positivity bounds the off-diagonal block by sqrt(p(1-p)).
        junction_work_bound = 2*h*old_spec["pulse_J_Hz"]*math.sqrt(p_hi*(1-p_hi))
        bias_Hz = (n+.5)*step if label == "compensated" else .5*step
        rows[label] = {
            "gap_center_GHz": hz*1e-9, "rail_leading_probabilities": rails,
            "rail_calibration_and_quadrature_error": numerical,
            "true_arrival_interval": [p_lo,p_hi],
            "recorded_arrival_interval": [max(0.,p_lo-miss),min(1.,p_hi+miss)],
            "neutral_memory_witness_lower_per_trigger": score_lower,
            "nominal_bias_work_per_true_arrival_J": h*bias_Hz,
            "mean_bias_work_interval_J_at_nominal_setting": [h*bias_Hz*p_lo,h*bias_Hz*p_hi],
            "bridge_switch_mean_abs_work_bound_J_for_empty_input_terminal": junction_work_bound,
            "relative_transverse_energy_change_interval_J_for_certified_source_sector":
                [-junction_work_bound-h*(hz+delta)*p_hi,junction_work_bound-h*(hz-delta)*p_lo]
        }
    a = rows["compensated"]["recorded_arrival_interval"][0]
    b = rows["fixed_first_bias"]["recorded_arrival_interval"][1]
    threshold = (a+b)/2
    shots = d["independent_holdout_samples_per_arm"]
    tail = math.exp(-shots*kl_binary(threshold,a)) + math.exp(-shots*kl_binary(threshold,b))
    p0, p1 = rows["compensated"]["true_arrival_interval"]
    deadline = d["fill_deadline_triggers"]
    charge_step_voltage = q/cap
    stored = (n*q)**2/(2*cap)
    c_error = d["relative_capacitance_halfwidth"]
    capacitance_endpoint_bias_error_Hz = (n+.5)*step*c_error/(1-c_error)
    assert a > b and rows["compensated"]["neutral_memory_witness_lower_per_trigger"] > 0
    assert tail < d["family_tail_probability"] and capacitance_endpoint_bias_error_Hz < delta
    assert math.isclose(stored, sum((j+.5)*q*q/cap for j in range(n)))
    return {
        "charge_step_frequency_GHz": step*1e-9,
        "pulse_area": area, "finite_pulse_Dyson_halfwidth": dyson,
        "extra_detuning_probability_halfwidth": offset_error,
        "one_charge_step_uV": charge_step_voltage*1e6,
        "eighth_plate_voltage_uV": n*charge_step_voltage*1e6,
        "next_compensation_voltage_uV": (n+.5)*charge_step_voltage*1e6,
        "reinforced_preset_energy_over_h_GHz": (n+.5)*step*1e-9,
        "bias_voltage_total_error_allowance_uV": h*delta/q*1e6,
        "endpoint_capacitance_error_contribution_MHz": capacitance_endpoint_bias_error_Hz*1e-6,
        "eighth_stored_energy_J": stored,
        "stored_energy_over_kBT": stored/(k*temp),
        "ninth_increase_J": (n+.5)*q*q/cap,
        "uncompensated_beyond_first_work_J": n*q*q/cap,
        "equilibrated_classical_capacitor_rms_uV": math.sqrt(k*temp/cap)*1e6,
        "fresh_shot_rows": rows,
        "threshold_event_fraction": threshold,
        "two_arm_wrong_side_probability_sum_upper": tail,
        "expected_number_triggers_to_8_if_no_deadline_and_no_faults": [n/p1,n/p0],
        "probability_deadline_miss_given_certified_conditional_rates_upper":
            downward_binomial_cdf(n-1,deadline,p0),
        "pointer_union_bound_during_fill": deadline*miss,
        "unconditional_lower_batch_qualification_with_registered_failures":
            1-d["registered_charge_history_failure_ceiling_per_fill"]-
            deadline*miss-downward_binomial_cdf(n-1,deadline,p0),
        "maximum_extra_unidentified_corrupt_trigger_fraction_from_compensated_witness_only":
            rows["compensated"]["neutral_memory_witness_lower_per_trigger"] /
            (1+rows["compensated"]["neutral_memory_witness_lower_per_trigger"]),
        "one_balanced_bit_reset_kBT_ln2_J": k*temp*math.log(2)
    }


def rounded(x):
    if isinstance(x, dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return float(format(x,".11g")) if isinstance(x,float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = rounded(calculate(read("inputs.json")))
    path = ROOT/"results.json"
    if args.check:
        assert result == read("results.json")
        print("3767: capacitor ladder, thermal pulse at both presets, bias work and partner witness verified.")
    else:
        with path.open("x",encoding="utf-8") as f:
            f.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
