"""Couple the actual ring occupations to a four-configuration exchange cell."""

import argparse
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def loads(settings):
    singles = np.eye(4)
    doubles = np.array([singles[i] + singles[j] for i, j in combinations(range(4), 2)])
    out = []
    for typ in (0, 1):
        weights = np.vstack((
            np.zeros((settings["neutral_count_A_B"][typ], 4)),
            np.repeat(singles, settings["one_color_each_count_A_B"][typ], axis=0),
            np.repeat(doubles, settings["two_color_each_of_six_count_A_B"][typ], axis=0)))
        assert len(weights) == 18
        out.append(weights)
    return out


class Cell:
    def __init__(self, settings, theta, direction):
        self.hop = settings["ring_hopping"]
        self.barrier = settings["double_occupancy_cost"]
        self.transfer = settings["package_hopping"]
        self.cosines = []
        self.angles = []
        self.stiffness = []
        self.matrix0 = np.diag([0., 0., self.barrier, self.barrier])
        self.matrix0[:2, 2:] = -self.transfer
        self.matrix0[2:, :2] = -self.transfer
        for weights in loads(settings):
            phase = weights @ settings["source"] * theta / 4
            charges = weights @ direction
            assert abs(np.sum(charges * np.sin(phase))) < 1e-14
            self.cosines.append(np.cos(phase))
            self.angles.append(charges)
            self.stiffness.append(self.hop / 8 * np.dot(charges ** 2, np.cos(phase)))
        self.levels, self.vectors = np.linalg.eigh(self.matrix0)
        self.gap = self.levels[1] - self.levels[0]

    def packages(self, strain):
        # The weights cancel the terms odd in this P or Q deformation.
        return [4 * self.hop * (np.sin(np.asarray(strain)[..., None] * q / 8) ** 2 @ c)
                for c, q in zip(self.cosines, self.angles)]

    def matrices(self, left, right):
        al, bl = self.packages(left)
        ar, br = self.packages(right)
        diag = np.stack((al + br, bl + ar, al + bl, ar + br), axis=-1)
        H = np.broadcast_to(self.matrix0, diag.shape + (4,)).copy()
        H[..., np.arange(4), np.arange(4)] += diag
        return H

    def static(self, strain):
        al, bl = self.packages(strain)
        common = (al + bl) / 2
        bias = (al - bl) / 2
        shift = np.linalg.eigvalsh(self.matrices(strain, 0))[0] - self.levels[0] - common
        ideal = -bias ** 2 / (self.gap / 2 + math.hypot(self.gap / 2, bias))
        return {"common_ring_energy": common, "full_extra_ground_energy": shift,
                "ideal_two_state_extra_ground_energy": ideal}

    def pulse(self, amplitude, omega, duration, steps):
        dt = duration / steps
        time = (np.arange(steps) + 0.5) * dt
        radius = amplitude * np.sin(math.pi * time / duration) ** 2
        matrices = self.matrices(radius * np.cos(omega * time), radius * np.sin(omega * time))
        energy, vectors = np.linalg.eigh(matrices)
        evolutions = (vectors * np.exp(-1j * energy * dt)[:, None, :]) @ vectors.transpose(0, 2, 1)
        state = self.vectors[:, 0].astype(complex)
        work = 0.
        previous = self.matrix0
        for current, evolution in zip(matrices, evolutions):
            work += np.vdot(state, (current - previous) @ state).real
            state = evolution @ state
            previous = current
        work += np.vdot(state, (self.matrix0 - previous) @ state).real
        amplitudes = self.vectors.T @ state
        probabilities = abs(amplitudes) ** 2
        read_delay = math.pi / (2 * self.gap)
        delayed = self.vectors @ (amplitudes * np.exp(-1j * self.levels * read_delay))
        assert abs(probabilities.sum() - 1) < 4e-10
        assert abs(work - np.dot(probabilities, self.levels - self.levels[0])) < 1e-9
        return {"odd_separate_probability": probabilities[1],
                "total_high_probability": probabilities[2:].sum(),
                "net_work": work,
                "left_A_right_B_minus_right_A_left_B_after_quarter_period":
                    abs(delayed[0]) ** 2 - abs(delayed[1]) ** 2}


def compute(settings):
    base = Cell(settings, settings["source_angle"], settings["P"])
    collision_prob = sum(base.vectors[2:, 0] ** 2)
    result = {"exchange_gap": base.gap, "effective_J": base.gap / 2,
              "zero_strain_levels": list(base.levels),
              "zero_strain_double_occupancy": collision_prob,
              "signed_read_delay": math.pi / (2 * base.gap), "linear": {}, "nonlinear": {}}
    for theta in (settings["source_angle"], settings["second_source_angle"]):
        k = 2 + math.cos(theta / 4)
        a, inertia = settings["bond_spacing"], settings["site_inertia"]
        linear = {"coherent_speed": a * math.sqrt(k / inertia),
                  "coherent_speed_at_alternative_unit_inertia": a * math.sqrt(k),
                  "coherent_frequencies": [2 * math.sqrt(k / inertia) * math.sin(q / 2)
                                           for q in settings["spectroscopy_q_times_spacing"]]}
        for label in ("P", "Q"):
            material = Cell(settings, theta, settings[label])
            ka, kb = material.stiffness
            assert abs((ka + kb) / 2 - k) < 1e-13
            linear[label] = {"K_A_B": [ka, kb],
                             "frozen_alternating_long_wave_speed":
                                 a * math.sqrt(2 * ka * kb / ((ka + kb) * inertia))}
            sites = np.arange(settings["bragg_sites"])
            bonds = np.eye(len(sites)) - np.roll(np.eye(len(sites)), 1, axis=1)
            cos_probe = np.cos(math.pi * sites / 2)
            sin_probe = np.sin(math.pi * sites / 2)
            for name, springs in (("mobile", np.full(len(sites), k)),
                                  ("frozen", np.where(sites % 2 == 0, ka, kb))):
                dynamical = bonds.T @ (springs[:, None] * bonds) / inertia
                eig, frames = np.linalg.eigh(dynamical)
                times = np.cos(np.sqrt(np.maximum(eig, 0)) * settings["bragg_time"])
                velocity = frames @ (times * (frames.T @ cos_probe))
                sine = sin_probe @ velocity / (cos_probe @ cos_probe)
                linear[label][name + "_cosine_impulse_to_sine_velocity"] = float(sine)
                if name == "mobile":
                    assert abs(sine) < 2e-12
        result["linear"][str(theta)] = linear
    k = 2 + math.cos(settings["source_angle"] / 4)
    band_top = 2 * math.sqrt(k / settings["site_inertia"])
    weak = Cell({**settings, "package_hopping": settings["weak_package_hopping"]},
                settings["source_angle"], settings["P"])
    resonance_q = 2 * math.asin(weak.gap / (2 * band_top))
    result["on_shell_weak_exchange"] = {
        "acoustic_band_top": band_top, "original_gap_exceeds_twice_band_top": int(base.gap > 2 * band_top),
        "weak_gap": weak.gap, "weak_J": weak.gap / 2, "matched_q_times_spacing": resonance_q,
        "quadratic_strain_contrast_amplitude_divided_by_wave_amplitude_squared": math.sin(resonance_q)}
    for label in ("P", "Q"):
        material = Cell(settings, settings["source_angle"], settings[label])
        ka, kb = material.stiffness
        d, k = (ka - kb) / 2, (ka + kb) / 2
        low = -(1 - collision_prob) * d ** 2 / (4 * material.gap)
        high = -collision_prob * k ** 2 / (4 * (material.barrier + material.gap))
        exact = material.static(0.0125)["full_extra_ground_energy"] / 0.0125 ** 4
        assert abs(exact - low - high) < 4e-7
        duration = settings["pulse_duration_in_inverse_gap"] / material.gap
        row = {"order_four_low_intermediate": low, "order_four_high_intermediate": high,
               "clamped_one_bond": {str(x): material.static(x) for x in settings["static_strains"]},
               "pulse_duration": duration, "drives": {}}
        for omega in settings["angular_drive_frequencies"]:
            row["drives"][str(omega)] = {}
            for a in settings["pulse_amplitudes"]:
                response = material.pulse(a, omega, duration, settings["pulse_intervals"])
                row["drives"][str(omega)][str(a)] = response
        comparison = material.pulse(0.4, 0.05, duration, 2 * settings["pulse_intervals"])
        row["max_refinement_difference_at_reference_pulse"] = max(
            abs(comparison[key] - row["drives"]["0.05"]["0.4"][key]) for key in comparison)
        assert row["max_refinement_difference_at_reference_pulse"] < 5e-6
        result["nonlinear"][label] = row
    return result


def compare(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(compare(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(compare(a, b) for a, b in zip(x, y))
    return math.isclose(x, y, rel_tol=5e-7, abs_tol=2e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    path = HERE / "results.json"
    if args.check:
        assert compare(result, json.loads(path.read_text(encoding="utf-8")))
        print("3360 spectra, stiffness, fourth-order energy, driven parity and work OK")
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
