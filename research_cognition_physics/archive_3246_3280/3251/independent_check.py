"""Thermal spectator of an ion-motion clock. Frequencies in Hz, times in seconds."""
import argparse
import json
from pathlib import Path

import numpy as np


def coherence(nbar, turns):
    return 1 / (1 + nbar * (1 - np.exp(-2j * np.pi * turns)))


def timing_halfwidth(nbar, frequency, visibility):
    sine = np.sqrt((visibility**-2 - 1) / (4 * nbar * (nbar + 1)))
    return np.arcsin(sine) / (np.pi * frequency)


def calculate():
    frequency = 20.5
    revival, width = 0.0505, 0.0005
    nbar = 9.
    period = 1 / frequency
    half = coherence(nbar, 0.5)
    best = (1 + abs(half)) / 2
    thermal_phase = np.exp(-1j * np.pi * nbar)
    goal = 0.99
    turns = np.linspace(0, 1, 31)
    for n in [5., nbar, 17.]:
        levels = np.arange(1024)
        probabilities = (n/(1+n))**levels / (1+n)
        direct = probabilities @ np.exp(-2j*np.pi*np.outer(levels, turns))
        assert np.allclose(direct, coherence(n, turns))
        delta = timing_halfwidth(n, frequency, 2*goal-1)
        assert np.isclose(abs(coherence(n, frequency*(period+delta))), 2*goal-1)

    # Independently check the two-oscillator extension with a finite energy basis.
    levels = np.arange(320)
    boltzmann = (nbar/(1+nbar))**levels / (1+nbar)
    weights = np.outer(boltzmann, boltzmann)
    one_mode = levels[:, None] + np.zeros_like(levels)
    split_mode = (levels[:, None] + levels[None, :])/2
    occupations, revivals = [], []
    for source in (one_mode, split_mode):
        occupations.append(np.sum(weights*source))
        revivals.append(abs(np.sum(weights*np.exp(-2j*np.pi*source))))
    assert np.allclose(occupations, [nbar, nbar])
    assert np.allclose(revivals, [1, (1+2*nbar)**-2])
    return {
        "primary_observed_or_reported": {
            "clock_and_spectator_bare_MHz_rounded": [2.97, 3.61],
            "independent_added_phonon_shift_magnitude_Hz": frequency,
            "trap_axial_COM_kHz": 1716,
            "thermal_occupation_and_independent_interval": [nbar, 5, 17],
            "revival_fit_ms_and_width": [1000*revival, 1000*width],
            "revival_fit_thermal_occupation_and_width": [9, 2]},
        "withheld_revival": {
            "period_predicted_ms": 1000*period,
            "measured_minus_predicted_ms": 1000*(revival-period),
            "measured_over_predicted_minus_one": frequency*revival-1,
            "frequency_inferred_from_holdout_Hz": 1/revival,
            "frequency_interval_from_reciprocal_of_reported_time_width_Hz": [
                1/(revival+width), 1/(revival-width)],
            "predicted_minus_holdout_central_frequency_Hz": frequency - 1/revival},
        "thermal_clock_predictions_before_technical_noise": {
            "mean_shift_magnitude_Hz": frequency*nbar,
            "half_period_ms": 500*period,
            "thermal_visibility_at_half_period": abs(half),
            "ideal_Bell_fidelity_using_best_single_phase": best,
            "ideal_Bell_fidelity_using_mean_clock_phase": (1+(half*thermal_phase.conjugate()).real)/2,
            "best_Bell_fidelity_for_nbar_5_and_17_at_half": [
                (1+abs(coherence(n, .5)))/2 for n in [5,17]],
            "fidelity_goal": goal,
            "allowed_timing_halfwidth_ms_for_nbar_5_9_17": [
                1000*timing_halfwidth(n, frequency, 2*goal-1) for n in [5,nbar,17]]},
        "equal_static_slope_for_two_degenerate_thermal_modes": {
            "slopes_Hz_at_nbar9": [frequency*nbar]*2,
            "single_and_split_visibility_at_1_over_frequency": [1, (1+2*nbar)**-2],
            "single_and_split_best_Bell_F_at_1_over_frequency": [1, (1+(1+2*nbar)**-2)/2],
            "predicted_per_phonon_on_first_and_second_mode_Hz": [
                [frequency, 0], [frequency/2,frequency/2]]}}


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    return float(f"{value:.12g}") if isinstance(value, (float, np.floating)) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = clean(calculate())
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
        print("3251 independent verified")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
