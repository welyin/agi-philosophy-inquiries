"""Predict signed two-body recoil from an ordered template calibration."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def bright_ray(angle, sign):
    return np.array([math.sqrt(2 / 3), np.exp(1j * sign * angle) / math.sqrt(3)])


def switching_probability(detuning, coupling, time):
    frequency = math.hypot(detuning, 2 * coupling)
    return (2 * coupling / frequency * math.sin(time * frequency / 2)) ** 2


def predict(source, receiver, gap, k, hbar, duration):
    reduced_mass = source * receiver / (source + receiver)
    recoil = (hbar * k) ** 2 / (2 * reduced_mass)
    j = math.sqrt(2) * gap / 3
    plus = 2 / 3 * switching_probability(recoil + gap / 3, j, duration / hbar)
    minus = 1 / 3 * switching_probability(recoil - gap / 3, j, duration / hbar)
    kinetic = (plus + minus) * recoil
    loading = 4 * gap / 9
    return {
        "reduced_mass": reduced_mass,
        "recoil_energy_over_gap": recoil / gap,
        "histogram_minus_zero_plus_when_sign_positive": [minus, 1 - minus - plus, plus],
        "receiver_mean_over_hbar_k": plus - minus,
        "source_mean_over_hbar_k": minus - plus,
        "final_kinetic_energy_source_receiver": [
            kinetic * reduced_mass / source, kinetic * reduced_mass / receiver
        ],
        "switch_work_on_off": [loading, kinetic - loading],
    }


def calculate():
    setup = json.loads((HERE / "inputs.json").read_bytes())
    gap, hbar = setup["gap"], setup["hbar"]
    k = math.sqrt(2 * setup["mass_unit"] * gap) / hbar
    duration = 2 * math.pi * hbar / (gap * math.sqrt(8 / 3))
    calibration = {}
    for sign in (1, -1):
        angles = 2 * math.pi * np.array(setup["three_template_angles_in_turns_of_kr"])
        rays = [bright_ray(angle, sign) for angle in angles]
        overlaps = [np.vdot(rays[i], rays[(i + 1) % 3]) for i in range(3)]
        cyclic = np.prod(overlaps)
        assert np.allclose(cyclic, sign * 1j / (3 * math.sqrt(3)))
        assert np.allclose(np.abs(overlaps) ** 2, [1 / 3] * 3)
        calibration[str(sign)] = {
            "two_template_mismatch": [(1 - abs(w) ** 2) / 2 for w in overlaps],
            "ordered_cycle_mean_real_imag": [cyclic.real, cyclic.imag]
        }
    guards = json.loads((HERE.parent / "2057/independent_results.json").read_bytes())
    assert guards["target_and_template"]["aligned"]["singlet_sign_table"] == ["2/3", "0", "0", "1/3"]
    bodies = [predict(setup["source_mass"], receiver, gap, k, hbar, duration)
              for receiver in setup["receiver_masses"]]
    light, heavy = bodies
    assert light["histogram_minus_zero_plus_when_sign_positive"][2] < 1e-28
    assert light["receiver_mean_over_hbar_k"] < 0 < heavy["receiver_mean_over_hbar_k"]
    for case in bodies:
        assert math.isclose(sum(case["switch_work_on_off"]), sum(case["final_kinetic_energy_source_receiver"]))
    return {"duration_gap_over_hbar": duration * gap / hbar,
            "period_of_ring": 2 * math.pi * setup["body_modes_in_one_turn"] / k,
            "ordered_template_calibration": calibration, "light_heavy": bodies,
            "three_independent_roots_accepted_probability": (3 / 8) ** 3}


def normalized(obj):
    if isinstance(obj, dict):
        return {key: normalized(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [normalized(value) for value in obj]
    return round(float(obj), 11) or 0.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(normalized(calculate()), indent=2) + "\n").encode()
    result = HERE / "results.json"
    if args.check:
        assert json.loads(result.read_bytes()) == json.loads(data)
    else:
        result.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
