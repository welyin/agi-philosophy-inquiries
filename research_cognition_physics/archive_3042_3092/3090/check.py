"""Andreev energy differences, signed currents and finite-window SQUID readouts."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
PI = math.pi


def run():
    info = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    charge = info["si"]["electron_charge_C"]
    planck = info["si"]["planck_J_s"]
    flux_quantum = planck / (2 * charge)
    hbar = planck / (2 * PI)
    calibration = info["bretheau"]["calibration"]
    observed = info["bretheau"]["comparisons"]
    channels = calibration["transmissions_from_IV"]
    gap = calibration["gap_ueV"] * charge * 1e-6
    gamma = calibration["switch_phase_shift_over_pi_approx"]

    def andreev(phase, transmission):
        return gap * math.sqrt(1 - transmission * math.sin(phase / 2)**2)

    def g_current(phase, transmission):
        return charge * gap**2 * transmission * math.sin(phase) / (2 * hbar * andreev(phase, transmission))

    phase = PI * (1 + gamma)
    ground_currents = [1e9 * g_current(phase, tau) for tau in channels]
    gaps = [2 * andreev(PI, tau) / gap for tau in channels]
    observed_shift = observed["source_current_shift_at_pi_nA_approx"]
    grid_count = 16384
    areas = []
    for tau in channels:
        def excited_minus_ground(x):
            return -2 * g_current(x, tau)

        numerical = math.fsum(excited_minus_ground(PI * (k + 0.5) / grid_count)
                              for k in range(grid_count)) / grid_count
        endpoint = 4 * charge * 2 * (andreev(PI, tau) - andreev(0, tau)) / planck
        assert math.isclose(numerical, endpoint, rel_tol=2e-8)
        step = 1e-5
        spectral_slope = (andreev(phase + step, tau) - andreev(phase - step, tau)) / (step * planck)
        assert math.isclose(4 * PI * charge * spectral_slope, excited_minus_ground(phase), rel_tol=1e-9)
        assert abs(g_current(PI, tau)) < 1e-20
        areas.append(1e9 * endpoint)
    hybrid = info["nichele"]
    branch_sum_A = sum(hybrid["critical_currents_uA"]) * 1e-6
    flux_fraction_bound = hybrid["kinetic_inductance_pH_approx"] * 1e-12 * branch_sum_A / (2 * flux_quantum)
    period = hybrid["period_uT"]
    offset = hybrid["aligned_offset_uT"]
    shortest_offset = abs((offset + period / 2) % period - period / 2)
    assert period * flux_fraction_bound < shortest_offset
    crossover = 1 - gamma
    return {
        "atomic_contact": {
            "predicted_pair_minima_over_delta": gaps,
            "predicted_pair_minima_GHz": [value * gap / planck / 1e9 for value in gaps],
            "measured_pair_minima_over_delta_approx": observed["pair_gaps_over_delta_approx"],
            "predicted_crossover_external_phase_over_pi": crossover,
            "reported_crossover_external_phase_over_pi_approx": observed["sign_crossover_over_pi_approx"],
            "calculated_g_state_currents_at_pulse_nA": ground_currents,
            "calculated_total_switching_shift_nA": sum(ground_currents),
            "reported_total_switching_shift_nA_approx": observed_shift,
            "prediction_minus_report_nA": sum(ground_currents) - observed_shift,
            "mean_ideal_excited_minus_ground_current_over_half_cycle_nA": areas,
            "predicted_max_first_channel_even_odd_separation_at_given_pulse_nA": abs(ground_currents[0]),
            "predicted_first_channel_even_even_separation_at_given_pulse_nA": 2 * abs(ground_currents[0]),
            "pulse_rise_rate_scale_MHz": 1 / calibration["rise_time_us_approx"]
        },
        "hybrid_device": {
            "inductive_term_nominal_max_flux_quanta": flux_fraction_bound,
            "equivalent_field_bound_uT": period * flux_fraction_bound,
            "shortest_observed_alignment_offset_mod_period_uT": shortest_offset,
            "required_remaining_phase_equivalent_at_least_uT_given_branch_scales": shortest_offset - period * flux_fraction_bound
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--check", action="store_true")
    options.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = run()
    path = HERE / "results.json"
    if args.write:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    elif args.check:
        saved = json.loads(path.read_text(encoding="utf-8"))
        for part, values in result.items():
            assert values.keys() == saved[part].keys()
            for name, actual in values.items():
                expected = saved[part][name]
                if isinstance(actual, list):
                    assert len(actual) == len(expected)
                    assert all(math.isclose(a, b, rel_tol=1e-11) for a, b in zip(actual, expected))
                else:
                    assert math.isclose(actual, expected, rel_tol=1e-11)
        print("3090: two spectral gaps, signed current, phase reversal, flux conjugacy and finite loop checked")
    else:
        print(json.dumps(result, indent=2))
