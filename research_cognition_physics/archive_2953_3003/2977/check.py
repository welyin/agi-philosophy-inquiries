"""Evaluate the two waveguide tap orders and the independent chip C readouts."""

import argparse
import cmath
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def waveguide_ports(taps_a, taps_b, step_phase, tap_rate):
    # Rates returned here have all been divided by 2 pi (MHz).
    def form_factor(taps):
        return sum(cmath.exp(1j * step_phase * x) for x in taps)

    cross = tap_rate * sum(
        cmath.exp(1j * step_phase * abs(x - y)) for x in taps_a for y in taps_b
    )
    ports = {
        "radiation_A": tap_rate * abs(form_factor(taps_a)) ** 2,
        "radiation_B": tap_rate * abs(form_factor(taps_b)) ** 2,
        "collective_decay": cross.real,
        "exchange": cross.imag / 2,
    }
    # Snap only phasor cancellation at machine precision in units of a tap rate.
    return {name: 0.0 if abs(value) < 1e-14 * tap_rate else value for name, value in ports.items()}


def timing(exchange_MHz):
    period_ns = 500 / exchange_MHz
    return {"period_ns": period_ns, "swap_ns": period_ns / 2, "equal_weights_ns": period_ns / 4}


def calculate(data):
    two = data["calibration_two_tap"]
    dark = two["dark_GHz"]
    tap_rate = two["individual_tap_gamma_over_2pi_MHz"]
    geometry = {
        "braided": two["tap_coordinates_B_braided"],
        "separate": data["countermodel_B_tap_coordinates"],
    }
    spectrum = {}
    for freq in [dark] + data["proposed_chip_A_test_frequencies_GHz"]:
        ratio = freq / dark
        phase = ratio * math.pi / 2
        rate = tap_rate * ratio ** 2
        ports = {key: waveguide_ports(two["tap_coordinates_A"], taps, phase, rate)
                 for key, taps in geometry.items()}
        braided = ports["braided"]
        separate = ports["separate"]
        assert math.isclose(braided["radiation_B"], separate["radiation_B"], abs_tol=1e-12)
        assert math.isclose(braided["exchange"],
                            rate * (3 * math.sin(phase) + math.sin(3 * phase)) / 2)
        assert math.isclose(4 * separate["exchange"] ** 2 + separate["collective_decay"] ** 2,
                            separate["radiation_A"] * separate["radiation_B"], abs_tol=1e-12)
        spectrum[str(freq)] = ports

    dark_exchange = spectrum[str(dark)]["braided"]["exchange"]
    measured = data["two_tap_holdout"]["abs_g_over_2pi_MHz"]
    time_a, time_b = two["T1_chip_A_us"]
    separated_max = 1 / (4 * math.pi * math.sqrt(time_a * time_b))
    spec = data["illustrative_bounds_not_reported_errors"]
    gamma_low, gamma_high = (tap_rate * (1 + sign * spec["tap_rate_relative"])
                             for sign in (-1, 1))
    c = math.cos(spec["common_step_phase_rad"])
    # 3c - 2c^3 is decreasing from c_min to 1 for this phase range.
    assert c > math.sqrt(0.5)
    braided_high = gamma_high * (3 * c - 2 * c ** 3)
    sep_high = separated_max / spec["lower_lifetime_fraction"]
    read = spec["exchange_readout_over_2pi_MHz"]
    assert gamma_low - read > sep_high + read

    three = data["three_tap_chip_C"]
    times = timing(three["resonant_abs_g_over_2pi_MHz"])
    fidelity = three["readout_corrected_Bell_fidelity"]
    p_radius = math.sqrt(fidelity * (1 - fidelity))
    receive = [0.5 - p_radius, 0.5 + p_radius]
    gated_photon = data["h_J_s"] * three["dark_frequencies_GHz"][1] * 1e9
    return {
        "rates_over_2pi_MHz_by_frequency_GHz": spectrum,
        "chip_A_dark": {
            "heldout_exchange_MHz": measured,
            "central_residual_MHz": dark_exchange - measured,
            "full_splitting_MHz": 2 * dark_exchange,
            "ideal_timing_prediction": timing(dark_exchange),
            "single_excitation_energy_J": data["h_J_s"] * dark * 1e9,
            "measured_total_population_decay_per_us": [1 / time_a, 1 / time_b],
            "separated_waveguide_exchange_upper_over_2pi_MHz": separated_max,
            "observed_over_upper": measured / separated_max,
            "separated_required_extra_path_lower_over_2pi_MHz": measured - separated_max,
        },
        "illustrative_readout_intervals_MHz": {
            "braided": [gamma_low - read, braided_high + read],
            "separate_with_both_lifetime_lower_bounds": [0, sep_high + read],
        },
        "chip_C": {
            "timing": times,
            "predicted_minus_reported_period_ns": times["period_ns"] - three["population_period_ns"],
            "tomographic_coherence_lower": fidelity - 0.5,
            "receiving_qubit_population_interval": receive,
            "resonant_energy_interval_J_if_return_preserves_populations": [p * gated_photon for p in receive],
        },
    }


def same(left, right):
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same(v, right[k]) for k, v in left.items())
    if isinstance(left, list):
        return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-33)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--write", action="store_true")
    actions.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(json.loads((HERE / "inputs.json").read_bytes()))
    path = HERE / "results.json"
    if args.write:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        assert same(result, json.loads(path.read_bytes()))
        print("2977: dark-point exchange, separated-tap bound and tomography checks passed")
