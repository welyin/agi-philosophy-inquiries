"""Independent photon-reflection test. Frequencies are divided by 2*pi in MHz."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np


def calculate():
    # Welte et al., PRX 8, 011018, App. C. Sum partial widths before normalizing.
    g, gamma = 7.8, 3.0
    kr, kt, km = 2.29, 0.09, 0.13
    kappa = kr + kt + km
    occupation = np.asarray(list(product([0, 1], repeat=2)))
    channels = []
    for coupled in occupation:
        denominator = kappa * gamma + sum(coupled) * g**2
        reflected = 1 - 2 * kr * gamma / denominator
        leakage = 2 * gamma * np.sqrt(kr * np.array([kt, km])) / denominator
        atomic = 2 * np.sqrt(kr * gamma) * g * coupled / denominator
        channels.append(np.r_[reflected, leakage, atomic])
    channels = np.asarray(channels)
    gram = channels @ channels.T
    assert np.allclose(np.diag(gram), 1)
    r = channels[:, 0]
    assert np.array_equal(np.sign(r), [-1, 1, 1, 1])
    ideal = np.sign(r) / 2

    def conditional(values):
        state = values / np.linalg.norm(values)
        concurrence = 2 * abs(np.linalg.det(state.reshape(2, 2)))
        return {
            "overlap_with_ideal_graph_state": (ideal @ state)**2,
            "concurrence": concurrence,
            "max_bell_overlap_with_local_rotations": (1 + concurrence) / 2,
            "Phi_Bell_flip_probability": (values[3] - values[0])**2
            / (2 * (values[3]**2 + values[0]**2)),
        }

    # This is a binary click detector. Multiple reflected photons are accepted.
    nbar, eta, dark = 0.13, 0.46, 0.002
    no_condition = np.exp(nbar * (gram - 1))
    click = no_condition * (1 - (1 - dark) * np.exp(-nbar * eta * np.outer(r, r)))
    assert np.linalg.eigvalsh(click)[0] > -1e-12
    click_rate = np.trace(click) / 4
    direct = np.mean(1 - (1 - dark) * np.exp(-nbar * eta * r**2))
    assert np.isclose(click_rate, direct)
    match = 0.92
    # In this sensitivity case matched and unmatched intensities are orthogonal.
    click_band = [np.mean(1 - (1 - dark) * np.exp(
        -nbar * eta * (match * r**2 + (1 - match) * unmatched)))
        for unmatched in [0., 1.]]
    a, b = np.sort(abs(r))[[0, -1]]
    p = b / (a + b)
    worst = 4 * a * b / (a + b)**2
    assert np.isclose(worst, (p*a + (1-p)*b)**2 / (p*a*a + (1-p)*b*b))
    return {
        "counts_order": ["down_down", "down_up", "up_down", "up_up"],
        "source_optical_rates_divided_by_2pi_MHz": {
            "g": g, "atomic_polarization": gamma, "port_decay_rates": [kr, kt, km],
            "summed_width": kappa, "rounded_total_in_paper": 2.5},
        "reflected_amplitude": r.tolist(),
        "single_photon_herald_for_each_input": (r*r).tolist(),
        "single_photon_return_probability_balanced_input": np.mean(r*r),
        "single_photon_balanced_with_herald": conditional(r),
        "same_reflected_powers_all_positive_amplitudes": conditional(abs(r)),
        "single_photon_all_outputs_accepted_ideal_state_fidelity": ideal @ gram @ ideal / 4,
        "mixed_cross_ratio": r[0] * r[3] / (r[1] * r[2]),
        "worst_conditional_pure_state_fidelity_including_purifying_partner": worst,
        "weak_pulse_binary_click_model": {
            "input": {"mean_photons": nbar, "detection_efficiency": eta,
                      "dark_per_pulse": dark, "mode_match_power_sensitivity_case": match},
            "click_probability_equal_populations": click_rate,
            "idealized_conditional_state_fidelity": ideal @ click @ ideal / np.trace(click),
            "click_rate_interval_if_unmatched_power_goes_to_orthogonal_modes": click_band},
        "experiment": {"observed_click_fraction": .042,
                       "Bell_fidelity_and_reported_width": [.76, .02],
                       "four_Bell_inputs_average_and_width": [.802, .008],
                       "four_Bell_outputs_truth_table_overlap_and_width": [.741, .016],
                       "published_full_model_Bell_fidelity": .77},
    }


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(f"{value:.12g}")
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = clean(calculate())
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
        print("3249 independent verified")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
