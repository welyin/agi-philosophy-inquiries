"""Cross-check Reed et al.'s ringdown and equilibrium thermometry against pulse storage."""
import argparse
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def calculate(inputs):
    linewidth, dw = inputs["table_2_decay_over_2pi_Hz"]
    n, dn = inputs["table_2_equilibrium_quanta"]
    t_mix, dt_mix = inputs["section_VG_mixed_input_population_fit_us"]
    t_dark, dt_dark = inputs["figure_10_no_input_population_fit_us"]
    kappa = 2 * math.pi * linewidth
    predicted_tau = 1e6 / (kappa * n)
    box_tau = [1e6 / (2*math.pi*f*z)
               for f, z in itertools.product([linewidth-dw, linewidth+dw], [n-dn, n+dn])]
    # These boxes describe the published error spans only, with no joint probability assignment.
    assert min(box_tau) > max(t_mix + dt_mix, t_dark + dt_dark)
    duration = inputs["holdout_model_time_us"] * 1e-6
    end = inputs["fock_maximum"] + 1
    n0 = inputs["cooled_initial_mean"]
    def thermal_statistics(decay_rate):
        mean = n0 + (n-n0) * -math.expm1(-duration * decay_rate)
        tail_base = mean / (1 + mean)
        return {"mean": round(mean, 8), "probability_n_ge_2": round(tail_base**2, 8),
                "probability_n_ge_cutoff": round(tail_base**end, 10)}
    equiv_T = (inputs["planck_J_s"]*inputs["table_2_mode_Hz"] /
               (inputs["boltzmann_J_per_K"] * math.log1p(1/n)))
    pulse_gamma = 1e6/t_mix
    predictions = thermal_statistics(kappa)
    adjusted = thermal_statistics(pulse_gamma/n)
    assert predictions["mean"] < adjusted["mean"] and adjusted["mean"] > 1
    return {
        "energy_ringdown_ms": round(1000/kappa, 7),
        "equilibrium_effective_temperature_mK": round(1e3*equiv_T, 6),
        "ringdown_times_equilibrium_per_s": round(kappa*n, 6),
        "ringdown_prediction_us": round(predicted_tau, 6),
        "endpoint_box_ringdown_prediction_us": [round(min(box_tau), 6), round(max(box_tau), 6)],
        "population_timescale_inverse_per_s": round(pulse_gamma, 6),
        "pulse_rate_to_independent_prediction_ratio": round(pulse_gamma/(kappa*n), 8),
        "width_if_fix_equilibrium_over_2pi_Hz": round(pulse_gamma/(2*math.pi*n), 7),
        "occupation_if_fix_ringdown": round(pulse_gamma/kappa, 7),
        "endpoint_box_rate_ratio_using_no_input_control": [
            round(min(box_tau)/(t_dark+dt_dark), 6), round(max(box_tau)/(t_dark-dt_dark), 6)],
        "holdout_control_using_ringdown_and_equilibrium": predictions,
        "holdout_control_using_fitted_rate_and_fixed_equilibrium": adjusted,
        "equilibrium_probability_n_greater_than_15": round((n/(1+n))**end, 8),
        "high_temperature_up_down_rate_relative_difference": round(1/n, 8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    verify = parser.parse_args().check
    results = calculate(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8")))
    path = HERE/"independent_results.json"
    if verify:
        assert json.loads(path.read_text(encoding="utf-8")) == results
        print("3907 independent ringdown, thermal rate and Fock tails agree")
    else:
        path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
