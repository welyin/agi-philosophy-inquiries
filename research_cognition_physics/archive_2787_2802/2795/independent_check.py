"""Separate audit using the occupied subspace rather than vacuum-pair amplitudes."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit():
    d = read(ROOT/"inputs.json")
    primary = read(ROOT/"results.json")
    h = np.diag([1.1, 1.8, -2.3, -3.2])
    S = np.diag([0, 0, 1, 1])
    pp = np.eye(4)-S
    f = np.sqrt([1/6, 1/3, 1/5, 3/10])
    g = pp@f / np.linalg.norm(pp@f)
    moment = float(f@abs(h)@f / 2)

    def free_mode_gate(v, angle):
        return np.eye(4) + np.expm1(-1j*angle)*np.outer(v, v.conj())

    def occupations(U):
        occupied = U@S@U.conj().T
        electron = float(np.real(g@occupied@g))
        work = float(np.trace(h@(occupied-S)).real)
        assert abs(np.trace(occupied-S)) < 1e-13
        return electron, work

    phi = d["pulse_angle"]
    first = free_mode_gate(f, phi)
    e1, h1 = occupations(first)
    assert abs(e1-0.25) < 1e-14 and abs(h1-moment) < 1e-13
    z = 2**(-8/5)
    q = z/(1+z)
    R = z/(3+z)
    observations = []
    for row, p_low in zip(primary["cases"], [1/3, 9/20]):
        hot = R + (1-R)*(1-p_low)*q
        assert abs(hot-row["flag"]) < 1e-12
        tagged = []
        works = []
        for sign, label in [(1, "forward"), (-1, "inverse")]:
            electron, energy = occupations(free_mode_gate(f, sign*phi)@first)
            tagged.append(hot*electron)
            works.append(hot*(energy-h1))
            assert abs(tagged[-1]-row["joint_electron_"+label]) < 1e-11
            assert abs(works[-1]/moment-row[label+"_second_window_source_over_moment"]) < 1e-11
        observations.append({"p": hot, "flagged_forward_minus_inverse": tagged[0]-tagged[1],
                             "second_work_difference_in_units_of_H1": (works[0]-works[1])/moment})
    part = []
    for sign, gold in zip([1, -1], primary["changed_phase_conditional_pair_probabilities"]):
        electron, energy = occupations(free_mode_gate(f, sign*phi/2)@first)
        assert abs(electron-gold) < 1e-11
        part.append(electron)
    # Inverting a mode with the same norms and a different relative band phase need not refund.
    wrong = np.array([1,1,-1,-1])*f
    wrong_e, wrong_w = occupations(free_mode_gate(wrong, -phi)@first)
    assert wrong_e > 0.7 and wrong_w > 2*moment
    radius = math.hypot(d["packet_longitudinal_half_width"], math.sqrt(2)*d["packet_transverse_half_width"])
    corig = math.sqrt(2)*(radius+math.sqrt(3)/d["mass_old_units"])+d["final_time_old_units"]
    total = 4*corig/d["readout_inner_radius"] + 4*phi*d["matched_profile_norm_error"] + d["flag_and_readout_error"]
    separation = observations[0]["flagged_forward_minus_inverse"]-observations[1]["flagged_forward_minus_inverse"]-2*total
    work_separation = 1.5*observations[1]["p"]*d["mass_old_units"]-4*d["energy_meter_window_error"]
    assert abs(total-primary["total_joint_probability_error"]) < 1e-10
    assert abs(separation-primary["heldout_hot_vs_matched_forward_separation_lower"]) < 1e-10
    assert abs(work_separation-primary["signed_second_window_source_separation_lower"]) < 1e-10
    return {"round": 2795, "status": "PASS", "one_particle_sea_trace_charge_error_below": 1e-13,
            "finite_nonflat_dispersion_H1": moment, "cases": observations,
            "third_angles_electron_probability": part, "wrong_mode_inverse_electron_probability": wrong_e,
            "certified_forward_window_difference_lower": separation,
            "certified_signed_work_difference_lower": work_separation}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = ROOT/"independent_results.json"
    result = audit()
    if args.write:
        target.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    if args.check:
        assert read(target) == result
    print("2795 independent PASS")


if __name__ == "__main__":
    main()
