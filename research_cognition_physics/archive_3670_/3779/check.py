"""Equal-clock orbital coherence test on a closed mechanical trajectory."""
import argparse
import cmath
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def tidy(value):
    if isinstance(value, dict):
        return {k: tidy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [tidy(v) for v in value]
    if isinstance(value, float):
        return float(format(value, ".11g"))
    return value


def calculate(d):
    mech = read(d["thermal_protocol"])
    split = read(d["split_contract"])
    p_split = read(d["split_data"])["one_way_probability_with_registered_errors"][0]
    t1, t2 = d["fast_motion_ns"], d["slow_motion_ns"]
    total, slot = d["total_hold_ns"], d["turn_slot_ns"]
    duration = total * 1e-9
    distance = d["stroke_length_m"]
    q = t1 / t2
    theta_ratio = (t2 / 2 + slot) / (t1 / 2 + slot)
    pivot = 1 / math.sqrt(2)
    absolute = d["statistical_component_halfwidth"] + d["absolute_component_readout_systematic"]
    # All initial flags kept. A false flag and a true flag each have a
    # bounded component in [-1,1], even if their records are adversarial.
    absolute += 2 * split["spurious_split_assignment_fraction_of_split_flags_max"]
    radius = math.sqrt(2) * absolute
    family = d["family_failure_probability"]
    groups = 2 * d["number_of_arms"]
    n = math.ceil(2 * math.log(2 * groups / (family / 2)) / d["statistical_component_halfwidth"]**2)
    need = n * groups
    log_source = math.log(2 / family)
    mu = need + log_source + math.sqrt(log_source**2 + 2 * need * log_source)
    source_p = p_split * d["true_sector_herald_efficiency_design_min"]
    source_cap = math.ceil(mu / source_p)
    baseline = math.exp(-duration * (mech["constant_odd_loss_rate_upper_s"]
                                      + mech["constant_orbital_dephasing_rate_upper_s"]))
    stat_phase = d["example_static_phase_rad"]
    echo_phase = d["example_echo_static_phase_rad"]
    gain = 2 * math.pi * d["example_shift_Hz"] * 1e-9
    def phase_at(t):
        return gain * (t/2 + slot)
    phase_branch = 2 * math.pi * d["end_frequency_shift_absolute_bound_Hz"] * (t1 / 2 + slot) * 1e-9
    motions = {}
    for t in (t1, t2):
        tau = t * 1e-9
        speed = math.pi * distance / (2 * tau)
        accel = math.pi**2 * distance / tau**2
        assert speed < mech["actual_speed_limit_m_s"] and accel < mech["actual_acceleration_limit_m_s2"]
        motions[str(t)] = {"center_hold_each_side_ns": (total - t - slot - d["end_analysis_ns"])/2,
                           "speed_m_per_s": speed, "acceleration_m_per_s2": accel,
                           "integral_v2_m2_per_s": distance**2 * math.pi**2 / (8 * tau)}
    examples = {}
    def band(r):
        return [max(0, r-radius), min(1, r+radius)]
    def summarize(r, angle):
        z = cmath.rect(r, angle)
        return {"real_imag": [z.real, z.imag], "radius": r, "radius_interval_if_centered": band(r)}
    for A in d["example_motion_dephasing_A_ns"]:
        fast, slow = baseline * math.exp(-A / t1), baseline * math.exp(-A / t2)
        base_band, fast_band = band(baseline), band(fast)
        assert fast_band[0] > 0
        inferred_slow = [
            max(0, base_band[0]**(1-q) * fast_band[0]**q - d["transfer_modulus_model_halfwidth"]),
            min(1, base_band[1]**(1-q) * fast_band[1]**q + d["transfer_modulus_model_halfwidth"])
        ]
        # Complex-disc error bound for independently measured phases.
        delta0 = math.asin(radius / baseline)
        delta1 = math.asin(radius / fast)
        assert phase_branch + delta0 + delta1 < math.pi
        # phi2 = (1-k) phi0 + k phi1 in the uniquely anchored branch.
        phase_prediction_halfwidth = (theta_ratio-1)*delta0 + theta_ratio*delta1 + d["transfer_phase_model_halfwidth_rad"]
        # Echo static amplitude may differ: use the ratio rather than
        # transferring the raw parked amplitude to another pulse setting.
        echo_prediction = [max(0,base_band[0]*(fast_band[0]/base_band[1])**q-d["transfer_modulus_model_halfwidth"]),
                           min(1,base_band[1]*(fast_band[1]/base_band[0])**q+d["transfer_modulus_model_halfwidth"])]
        examples[str(A)] = {
            "parked":summarize(baseline,stat_phase),"parked_echo":summarize(baseline,echo_phase),
            "training_plus_fast":summarize(fast,stat_phase+phase_at(t1)),
            "holdout_plus_slow":summarize(slow,stat_phase+phase_at(t2)),
            "holdout_minus_slow":summarize(slow,stat_phase-phase_at(t2)),
            "echo_either_slow":summarize(slow,echo_phase),
            "predicted_slow_radius_from_training_interval_if_centered":inferred_slow,
            "predicted_slow_echo_radius_from_training_interval_if_centered":echo_prediction,
            "predicted_plus_slow_phase_halfwidth_rad_if_centered":phase_prediction_halfwidth,
            "witness_Mermin_interval_if_observations_centered":[4*x for x in band(slow)],
            "stationary_odd_survival_at_design_limit":math.exp(-duration*mech["constant_odd_loss_rate_upper_s"]),
        }
    assert examples["0"]["holdout_plus_slow"]["radius_interval_if_centered"][0] > pivot
    assert examples["30"]["holdout_plus_slow"]["radius_interval_if_centered"][1] < pivot
    # A colored passage-memory mechanism can hide in calibration even with phase readout.
    v1 = d["example_motion_dephasing_A_ns"][1]
    const_path_amplitude = baseline * math.exp(-v1 / t1)
    diff = examples["30"]["holdout_plus_slow"]["radius"] - const_path_amplitude
    return {"motions_ns":motions,"Mermin_radius_threshold":pivot,"independent_halfwidth_component":absolute,
            "conservative_complex_radius_error":radius,"power_law_exponent":q,
            "phase_extrapolation_ratio":theta_ratio,"maximum_fast_phase_unwrap_bound_rad":phase_branch,
            "per_arm_per_component_initial_flags":n,"all_seven_arms_initial_flags":need,
            "maximum_design_source_triggers_at_joint_confidence":source_cap,
            "rate_baseline_odd_survival":math.exp(-duration*mech["constant_odd_loss_rate_upper_s"]),
            "shape_independent_passage_countermodel_heldout_radius":const_path_amplitude,
            "predicted_holdout_radius_difference_vs_passage":diff,"examples":examples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = tidy(calculate(read("inputs.json")))
    if args.check:
        assert result == read("results.json")
        print("3779: equal-time closed-path transfer, two quadratures, gates and source budget verified")
    else:
        with (ROOT/"results.json").open("x", encoding="utf-8") as out:
            out.write(json.dumps(result,indent=2,allow_nan=False) + "\n")
