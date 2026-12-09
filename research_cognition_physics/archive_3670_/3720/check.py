"""Numerical audit of the published Rb cavity scales and a proposed two-pulse test."""
from pathlib import Path
import argparse
import json
import math

ROOT = Path(__file__).resolve().parent


def thermal_occupation(quantum_uK, temperature_uK):
    return 1 / math.expm1(quantum_uK / temperature_uK)


def compute(inputs):
    v, design = inputs["values"], inputs["design"]
    f = v["frequency_Hz"]
    k = v["kB_J_K"]
    quantum_J = v["h_Js"] * f
    quantum_uK = quantum_J / k * 1e6
    optical_filter = 1 / (1 + (f / v["cavity_HWHM_Hz"]) ** 2)
    damping = math.tau * v["native_linewidth_Hz"]
    n0 = thermal_occupation(quantum_uK, v["initial_T_uK"])
    candidate_n, nerr = v["reported_TOF_occupancy"]
    r, rerr = v["measured_weak_sideband_ratio"]
    def ratio(n):
        return 1 + 1 / n
    def response(power):
        n = n0 + optical_filter * power / 2
        return {"C": power, "occupation": n, "red_over_blue": ratio(n)}
    def delta_temp(power, dt):
        return [power * dt / (cap * v["N_Rb87"] * k) * 1e9
                for cap in reversed(v["heat_capacity_in_NkB"])]
    powers = []
    for c in v["heating_illustration_C"]:
        power = damping * quantum_J * optical_filter * c / 2
        powers.append({"C": c, "resonant_W": power,
                       "temperature_rise_nK": [delta_temp(power, dt) for dt in v["duration_s"]]})
    red_n_bounds = [1/(r + rerr - 1), 1/(r - rerr - 1)]
    res = {
        "energy_quantum_uK": quantum_uK,
        "thermal_n_at_paper_T": n0,
        "thermal_n_at_thesis_T": thermal_occupation(quantum_uK, v["thesis_initial_T_uK"]),
        "classical_kT_over_hf_at_thesis_T": v["thesis_initial_T_uK"] / quantum_uK,
        "T_for_reported_mean_if_Gibbs_uK": quantum_uK/math.log1p(1/candidate_n),
        "ideal_zero_power_ratio": ratio(n0),
        "reported_TOF_based_ratio_center_and_box": [ratio(candidate_n),
                                                      ratio(candidate_n+nerr), ratio(candidate_n-nerr)],
        "weak_optical_ratio_box": [r-rerr,r+rerr],
        "n_box_from_weak_ratio": red_n_bounds,
        "C_box_required_by_ratio_if_no_other_heat": [2*(n-n0)/optical_filter for n in red_n_bounds],
        "filter_factor": optical_filter,
        "finite_drive_predictions_using_Gibbs": [response(c) for c in v["sideband_illustration_C"]],
        "resonant_power_and_conditional_bath_rise": powers
    }
    # For a positive delay the normalized ordering contrast equals the squared
    # surviving bright-mode amplitude (averaged over realizations, if necessary).
    delta = design["frequency_splitting_Hz"]
    tau = 1 / (2 * delta)
    eps_t = design["delay_jitter_s"]
    eps_f = design["fractional_split_error"]
    gamma_lo, gamma_hi = [math.tau * x for x in design["homogeneous_linewidth_Hz"]]
    slow_decay = math.exp(-gamma_lo*(tau-eps_t))
    fast_decay = math.exp(-gamma_hi*(tau+eps_t))
    phase_bounds = [math.pi*delta*(1-eps_f)*(tau-eps_t),
                    math.pi*delta*(1+eps_f)*(tau+eps_t)]
    max_cos2 = max(math.cos(a)**2 for a in phase_bounds)
    assert 0 < phase_bounds[0] < math.pi/2 < phase_bounds[1] < math.pi
    simultaneous_upper = slow_decay * max_cos2
    n = design["occupancy_for_ordered_counts"]
    single_rb = 1 + (n+1)/n
    single_br = 1 + n/(n+1)
    res["pair_order_design"] = {
        "ideal_zero_delay_g_red_blue": single_rb,
        "ideal_zero_delay_g_blue_red": single_br,
        "zero_delay_incoherent_equal_two_half_contrast": (single_rb-single_br)/2,
        "delay_us": tau * 1e6,
        "single_frequency_per_shot_rel_box": [fast_decay, slow_decay],
        "two_simultaneous_rel_upper": simultaneous_upper,
        "central_single_rel": math.exp(-damping*tau),
        "uniform_gap_after_two_readout_errors": fast_decay-simultaneous_upper-2*design["ratio_readout_halfwidth"]
    }
    # Exposure for this particular two-window counting protocol. First-moment
    # normalization, D(0), backgrounds and filters are assumed known here.
    counting = design["hypothetical_counting"]
    pair_rate_scale = damping * counting["C"] * optical_filter / 2
    detected_scale = pair_rate_scale * counting["live_gate_s"] * counting["efficiency_each_color"]
    uncorrelated_pair = detected_scale ** 2 * n * (n + 1)
    memory = math.exp(-damping * tau)
    rb = 1 + (n + 1) * memory / n
    br = 1 + n * memory / (n + 1)
    d0 = single_rb - single_br
    # Use independent runs for each order. Each trial is a rare Bernoulli pair.
    p_rb, p_br = rb * uncorrelated_pair, br * uncorrelated_pair
    per_trial_variance = p_rb * (1-p_rb) + p_br * (1-p_br)
    needed = per_trial_variance / (uncorrelated_pair * d0 * counting["relative_D0_standard_error"]) ** 2
    res["two_window_counting_example"] = {
        "net_uncollected_quanta_per_s": pair_rate_scale,
        "uncorrelated_pair_probability": uncorrelated_pair,
        "single_frequency_per_shot_red_blue_probability": p_rb,
        "single_frequency_per_shot_blue_red_probability": p_br,
        "preparations_per_order_for_target_standard_error": math.ceil(needed)
    }
    return res


def compare(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b)
        for key in a:
            compare(a[key], b[key])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=3e-12,abs_tol=1e-32),(a,b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute(json.loads((ROOT/"inputs.json").read_text(encoding="utf-8")))
    if args.check:
        compare(result, json.loads((ROOT/"results.json").read_text(encoding="utf-8")))
        print("PASS: absolute thermal and optical scales, finite drives, and pair-order bounds")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))
