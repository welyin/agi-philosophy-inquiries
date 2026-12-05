"""Direct red-sideband filtering, finite-pulse bounds and a displaced-oscillator check."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def read(path):
    return json.loads((BASE / path).read_text(encoding="utf-8-sig"))


def displacement(target, source):
    # <target|D(1)|source> from its normally ordered power series.
    laguerre = sum(
        (-1)**k * math.comb(max(target, source), min(target, source) - k)
        / math.factorial(k) for k in range(min(target, source) + 1)
    )
    sign = (-1)**max(0, source - target)
    return sign * math.exp(-0.5) * math.sqrt(
        math.factorial(min(target, source)) / math.factorial(max(target, source))
    ) * laguerre


def pass_probability(n, orders):
    answer = 1.0
    for j in orders:
        if n >= j:
            angle = math.pi * displacement(n-j, n) / (2 * abs(displacement(0, j)))
            answer *= math.cos(angle)**2
    return answer


def stress(levels, ratio, orders):
    # Project the *analytic* displacement, not the finite-Fock-space exponential.
    matrix = np.array([[displacement(t, s) for s in range(levels)] for t in range(levels)])
    active = np.eye(levels, dtype=complex)[:, :6]
    for j in orders:
        h = np.block([[np.diag(np.arange(levels)), ratio * matrix.T],
                      [ratio * matrix, np.diag(np.arange(levels) + j)]])
        eig, vec = np.linalg.eigh(h)
        time = math.pi / (2 * ratio * abs(displacement(0, j)))
        dark = (vec[:levels] * np.exp(-1j*eig*time)) @ vec[:levels].T
        active = dark @ active
    return np.sum(abs(active)**2, axis=0).tolist()


def compute():
    x = read("inputs.json")
    old, old_out = read(x["carrier_inputs"]), read(x["carrier_results"])
    gap = old["binding_gap_GeV"]
    assert old["dimensionless_relative_displacement"] == 1
    g = read(x["core_inputs"])["joint_portal_y"] * old["bare_color_singlet_port_form_factor_GeV"]
    hbar, q, arms = x["hbar_GeV_s"], x["thermal_q"], x["arms"]
    orders = x["red_orders"]
    assert orders == list(range(1, max(orders)+1)) and 0 < q < 1
    pulses = []
    for j in orders:
        t = math.pi / (2*g*abs(displacement(0, j)))
        averaging = 4*math.pi*g/gap * (1 + 2*g*t)
        offset = x["maximum_offset_error_GeV"]*t
        open_or_phase = sum(x["phase_noise_generator_and_open_rate_caps_GeV"])*t
        detector = max(x["false_bright_given_A"], x["false_dark_given_S"])
        other = x["other_meter_and_switch_channel_error_per_pulse"]
        pulses.append(dict(order=j, detuning_GeV=j*gap, coherent_time_s=t*hbar,
                           remote_sidebands_bound=averaging, unresolved_offset_error=offset,
                           phase_and_loss_bound=open_or_phase,
                           total_single_pulse_error=averaging+offset+open_or_phase+detector+other))
    total = sum(row["total_single_pulse_error"] for row in pulses)
    tail = q**(max(orders)+1)
    pmin = 1-q-total
    assert pmin > 0
    cutoff = x["initial_inventory_max_quanta_per_arm"]
    assert cutoff >= max(orders)
    weights = [(1-q)*q**n/(1-q**(cutoff+1)) for n in range(cutoff+1)]
    ideal_accept = sum(w * pass_probability(n, orders) for n, w in enumerate(weights))
    accepted_distance = (tail + 2*total)/pmin
    ystar = pmin**arms
    trials = math.ceil(math.log(x["target_incomplete_empty_inventory_probability"]) / math.log1p(-ystar))
    transport_s = old_out["loaded_gate_and_return_time_s"]
    swap_time = math.pi*hbar/(2*x["parallel_site_swap_coupling_GeV"])
    other = dict(load_five_pairs=5*x["full_instrument_error_per_site_swap"],
                 after_screen=arms*x["post_selection_heating_or_memory_error_per_arm"],
                 differential=arms*x["remaining_differential_H_GeV_per_arm_during_transport"]*transport_s/hbar,
                 finite_gap=old_out["four_slot_norm_error_finite_gap"],
                 open=old_out["registered_four_slot_open_error"],
                 shuttle_and_other=x["other_shuttle_and_transfer_error_combined"])
    stress_orders = x["stress_orders"]
    actual = {str(n): stress(n, x["stress_g_over_gap"], stress_orders) for n in x["stress_oscillator_levels"]}
    stress_ideal = [pass_probability(n, stress_orders) for n in range(6)]
    samples = list(actual.values())
    assert np.max(np.abs(np.asarray(samples[-1]) - samples[0])) < 1e-7
    assert np.max(np.abs(np.asarray(samples[-1]) - stress_ideal)) < 1e-5
    half_diamond = arms*accepted_distance+sum(other.values())
    assert all(abs(displacement(0, j)) > 0 for j in orders)
    assert max(pass_probability(n, orders) for n in orders) < 1e-28
    assert pass_probability(2, [1]) > 0.19
    assert half_diamond < 0.001
    assert abs(ideal_accept-weights[0]) <= tail
    return dict(pulses=pulses, screening_error_per_arm=total, untested_tail_bound=tail,
                pass_p_lower_per_arm=pmin, conditional_state_distance_per_arm=accepted_distance,
                one_star_pass_lower=ystar, independent_empty_stars_reserved=trials,
                preparation_shortfall_upper=(1-ystar)**trials,
                coherent_plus_read_preflight_wall_s=sum(r["coherent_time_s"] for r in pulses)
                    +len(orders)*x["switch_and_read_overhead_s_per_pulse"],
                parallel_five_pair_loading_s=swap_time, sequential_five_pair_loading_s=5*swap_time, old_loaded_transport_s=transport_s,
                finite_thermal_source_single_arm_pass=ideal_accept,
                conditional_excited_fraction_ideal=1-weights[0]/ideal_accept,
                only_first_probe_n2_pass=pass_probability(2, [1]),
                full_n2_pass=pass_probability(2, orders),
                ideal_max_prepared_vibrational_energy_GeV=arms*gap*cutoff,
                max_simultaneous_bias_energy_GeV=arms*max(orders)*gap,
                sum_absolute_bias_switch_expectations_bound_GeV=2*arms*sum(orders)*gap,
                extra_channel_errors=other, full_conditional_channel_bound=half_diamond,
                truncation_stress=actual,
                stress_ideal=stress_ideal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    answer = compute()
    result = BASE / "results.json"
    if args.write:
        result.write_text(json.dumps(answer, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.check or not args.write:
        saved = read("results.json")
        # LAPACK roundoff varies with the local binary and hardware.
        for key in answer:
            if key == "truncation_stress":
                assert all(np.allclose(val, saved[key][n], atol=2e-10, rtol=0)
                           for n, val in answer[key].items())
            else:
                assert saved[key] == answer[key], key
    print(f"ready star >= {answer['one_star_pass_lower']:.8f}, full error <= {answer['full_conditional_channel_bound']:.8g}")
