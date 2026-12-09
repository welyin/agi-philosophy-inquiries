"""Measure a common rotor from a weak-particle line spread and predict a color probe."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def kinetic(charge, angle, leaf):
    phase = np.exp(1j * charge * angle)
    links = np.array([[1, 1, leaf], [1, phase, 0]], dtype=complex)
    return np.block([[np.zeros((3, 3)), links.conj().T],
                     [links, np.zeros((2, 2))]])


def diagonalize(charge, weight, angle, k, recoil, leaf):
    hopping = kinetic(charge, angle, leaf)
    momenta = np.array([k, k, k - weight, k, k])
    values, vectors = np.linalg.eigh(hopping + recoil * np.diag(momenta ** 2))
    return values, vectors[:, 2], momenta


def observables(charge, weight, angle, k, recoil, leaf):
    values, state, momenta = diagonalize(charge, weight, angle, k, recoil, leaf)
    probability = abs(state) ** 2
    leaf_population = probability[2]
    mean = probability @ momenta
    variance = probability @ momenta ** 2 - mean ** 2
    assert abs(variance - weight ** 2 * leaf_population * (1 - leaf_population)) < 1e-10
    # Bond E1 -> O1, H_{O1,E1}=exp(i q alpha). Count actual signed conserved charge.
    current = 2 * charge * np.imag(np.exp(1j * charge * angle) * state[1] * state[4].conjugate())
    step = 1e-6
    energies = [diagonalize(charge, weight, angle + x, k, recoil, leaf)[0][2]
                for x in (-step, step)]
    assert abs(current + (energies[1] - energies[0]) / (2 * step)) < 1e-7
    # Cross-check with the cofactor determinant and its independent implicit derivatives.
    e = values[2] - recoil * k ** 2
    s = recoil * (weight ** 2 - 2 * k * weight)
    b = 2 - 2 * math.cos(charge * angle)
    P = e ** 4 - (4 + leaf ** 2) * e ** 2 + 2 * leaf ** 2 + b
    Q = e ** 4 - 4 * e ** 2 + b
    slope = P + e * (4 * e ** 3 - 2 * (4 + leaf ** 2) * e) - s * (4 * e ** 3 - 8 * e)
    assert abs(e * P - s * Q) < 1e-11
    assert abs(leaf_population - Q / slope) < 1e-10
    assert abs(current - 2 * charge * math.sin(charge * angle) * (e - s) / slope) < 1e-10
    return {
        "middle_energy_in_J": values[2], "leaf_probability": leaf_population,
        "initial_k_minus_mean_L_in_hbar": k - mean,
        "mechanical_L_minus_initial_k_in_hbar": mean - k,
        "mechanical_L_variance_in_hbar_squared": variance,
        "oriented_face_charge_current_in_J_over_hbar": current,
        "smallest_middle_neighbor_gap_in_J": min(values[3] - values[2], values[2] - values[1]),
    }


def rounded(values):
    return {key: round(float(value), 10) for key, value in values.items()}


def load_from_leaf(charge, weight, angle, k, recoil, leaf):
    state = np.array([0, 0, 1, 0, 0], dtype=complex)
    momenta = np.array([k, k, k - weight, k, k])
    duration = INPUT['loading_time_over_hbar_per_J'] / INPUT['loading_steps']
    for i in range(INPUT['loading_steps']):
        progress = (i + .5) / INPUT['loading_steps']
        # A smooth edge turn-on with stationary initial and final endpoints.
        amplitude = leaf * progress ** 2 * (3 - 2 * progress)
        h = kinetic(charge, angle, amplitude) + recoil * np.diag(momenta ** 2)
        values, vectors = np.linalg.eigh(h)
        state = vectors @ (np.exp(-1j * duration * values) * (vectors.conj().T @ state))
    target = diagonalize(charge, weight, angle, k, recoil, leaf)[1]
    return abs(np.vdot(target, state)) ** 2


def run():
    weak = INPUT["weak_mechanical_weight_from_a_single_particle"]
    packet = INPUT["mechanical_angular_weight_of_intact_five_particle_packet"]
    color, remainder = divmod(packet - INPUT["original_number_of_weak_labels"] * weak,
                              INPUT["original_number_of_color_labels"])
    assert not remainder and color % 12 == INPUT["old_face_charge"]["color"] % 12
    leaf = INPUT["leaf_over_face_hopping"]
    weak_q = INPUT["old_face_charge"]["weak"]
    color_q = INPUT["old_face_charge"]["color"]
    face = math.tau * INPUT["fixed_face_wilson_in_Z12"][0] / 12
    levels = diagonalize(weak_q, weak, face, 0, INPUT["physical_recoil_over_J"], leaf)[0]
    spread = sum((levels - np.mean(levels)) ** 2)
    measured_recoil = math.sqrt(1.25 * (spread - 2 * (4 + leaf ** 2))) / weak ** 2
    assert abs(measured_recoil - INPUT["physical_recoil_over_J"]) < 1e-12
    table = {}
    for r in INPUT["fixed_face_wilson_in_Z12"]:
        angle = math.tau * r / 12
        for name, charge, weight in (("weak", weak_q, weak), ("color", color_q, color)):
            for k in INPUT["sector_k"]:
                row = observables(charge, weight, angle, k, measured_recoil, leaf)
                row['finite_loading_light_probability'] = load_from_leaf(charge, weight, angle, k, measured_recoil, leaf)
                assert row['finite_loading_light_probability'] > .999
                if 2 * k == weight:
                    assert abs(row["middle_energy_in_J"] - measured_recoil * k ** 2) < 1e-12
                    assert abs(row["oriented_face_charge_current_in_J_over_hbar"]) < 1e-12
                table[f"{name}_r{r}_k{k}"] = rounded(row)
    alt = INPUT["omitted_color_lift_contrast"]
    alternative = rounded(observables(color_q, alt, face, -1, measured_recoil, leaf))
    return {"round": 3189, "inferred_color_mechanical_weight": color,
            "weak_centered_five_line_spread_in_J_squared": round(spread, 10),
            "inferred_recoil_energy_in_J": round(measured_recoil, 10),
            "cases": table, "alternative_same_Z12_color_lift": alt,
            "alternative_packet_weight": 3 * alt + 2 * weak,
            "alternative_color_r5_kminus1": alternative}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    destination = HERE / "results.json"
    if args.check:
        assert json.loads(destination.read_text(encoding="utf-8")) == result
        print("3189 OK: packet charge lift, weak spectral calibration, signed recoil and loop current")
    else:
        destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
