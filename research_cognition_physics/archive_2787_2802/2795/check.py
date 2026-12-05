"""Finite Dirac number kick and paid thermal control; rigorous enclosures plus a held-out trial."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


def controlled(angle):
    # Neutral vacuum/pair block, phase convention for B|vac> real positive.
    number = np.full((2, 2), 0.5, dtype=complex)
    return np.eye(2) + (np.exp(-1j*angle)-1)*number


def run():
    here = Path(__file__).resolve().parent
    task = json.loads((here / "inputs.json").read_text(encoding="utf-8"))
    past = json.loads((here / task["preparation_ledger"]).read_text(encoding="utf-8"))
    mass = task["mass_old_units"]
    angle = task["pulse_angle"]
    time = task["final_time_old_units"]
    ax, az = task["packet_transverse_half_width"], task["packet_longitudinal_half_width"]
    initial_radius = math.sqrt(2*ax**2+az**2)
    c1 = math.sqrt(2)*(initial_radius+math.sqrt(3)/mass) + time
    cut = 4*c1/task["readout_inner_radius"]
    gate = 4*angle*task["matched_profile_norm_error"]
    error = cut + gate + task["flag_and_readout_error"]
    cases = []
    for name in ("matched", "positive_temperature_hot"):
        p = past["cases"][name]["resulting_high_excitation"]
        probabilities = []
        for second in (angle, -angle):
            amplitudes = controlled(second) @ controlled(angle) @ np.array([1, 0])
            pair = float(abs(amplitudes[1])**2)
            probabilities.append(p*pair)
        assert abs(probabilities[0] - 0.75*p) < 1e-14 and probabilities[1] < 1e-26
        cases.append({
            "history": name, "flag": p, "joint_electron_forward": round(probabilities[0], 12),
            "joint_electron_inverse": 0.0, "intermediate_field_energy_over_moment": round(p, 12),
            "final_field_energy_over_moment": round(3*p, 12),
            "forward_second_window_source_over_moment": round(2*p, 12),
            "inverse_second_window_source_over_moment": round(-p, 12),
        })
    observed_contrast = cases[0]["joint_electron_forward"] - cases[1]["joint_electron_forward"]
    assert observed_contrast-2*error > 0
    # Two separate estimates of the signed second-window work: before/after in
    # each of two independent settings, with the same absolute meter allowance.
    minimum_energy_contrast = 3*cases[1]["flag"] * mass/2 - 4*task["energy_meter_window_error"]
    assert minimum_energy_contrast > 0
    # Held-out signal phase, for which a merely binary "drive on" model fails.
    retained = []
    for one, two in itertools.product([angle], [math.pi/6, -math.pi/6]):
        pair = abs((controlled(two) @ controlled(one))[1, 0])**2
        assert abs(pair - math.sin((one+two)/2)**2) < 1e-14
        retained.append(round(float(pair), 12))
    return {
        "packet": "1230 normalized b8 at nominal small area; old hbar=c=m=1",
        "detector_effect_error": round(cut, 10),
        "two_gate_norm_error": round(gate, 10),
        "total_joint_probability_error": round(error, 10),
        "heldout_hot_vs_matched_forward_separation_lower": round(observed_contrast-2*error, 10),
        "signed_second_window_source_separation_lower": round(minimum_energy_contrast, 10),
        "changed_phase_conditional_pair_probabilities": retained,
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    target = Path(__file__).with_name("results.json")
    if args.write:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.check and json.loads(target.read_text(encoding="utf-8")) != result:
        raise SystemExit("Dirac source table differs")
    print(json.dumps(result, indent=2))
