"""Closed-box translation and an energy-invisible pair of balanced angular kicks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def calculate(cfg):
    energies = read(HERE / cfg["port_events"])
    slots = read(HERE / cfg["slot_source"])
    m = read(HERE / cfg["mechanical_source"])
    length = read(HERE / cfg["length_source"])
    d = cfg["relative_probe"]
    ce = cfg["energy_center_example"]
    h, kb = length["h_J_s"], length["kB_J_K"]
    hbar = h / (2*math.pi)
    E = h * energies["gap_Hz"]
    I = m["mechanical_mass_kg"]*cfg["inertia_radius_m"]**2
    freq, quality = m["mechanical_frequency_Hz"], m["mechanical_Q"]
    w, period = 2*math.pi*freq, 1/freq
    a = w/(2*quality)
    duration = slots["slot_s"]
    D = ce["port_separation_in_cells"] * length["ell_m"]
    rest_energy = ce["illustrative_total_rest_mass_kg"] * ce["speed_of_light_m_s"]**2
    U = hbar*w / (2*math.tanh(hbar*w/(2*kb*m["temperature_K"])))
    var = 2*U/(I*w*w)
    read_delay = period/4
    center_impulses = np.array([-duration/2, duration/2])

    def impulse_to_angle(dt):
        return np.exp(-a*dt)*np.sin(w*dt)/(I*w)

    value = float(2*hbar*sum(impulse_to_angle(read_delay-center_impulses)))
    max_offset = duration*(0.5+d["kick_in_slot_halfwidth_fraction"])
    # Both impulses have magnitude hbar, same sign, and any timing within their two slots.
    low = 4*hbar/(I*w)*math.exp(-a*(read_delay+max_offset))*math.cos(w*max_offset)
    hi = 4*hbar/(I*w)*math.exp(-a*(read_delay-max_offset))
    assert 0 < low <= value <= hi and max_offset < period/4
    records = []
    for r in energies["cases"]:
        rates = r["two_order_probabilities"]
        records.append({"route_correlation": r["theta"], "accepted_fraction": sum(rates),
                        "right_left_minus_left_right": rates[0]-rates[1],
                        "signed_relative_angle_per_ready_trial_rad": value*sum(rates),
                        "untagged_selected_angle_per_ready_trial_rad": value*(rates[0]-rates[1])})

    # Reversing the coupling to both end rotors preserves each relative kinetic
    # and spring energy under parity, including the work to apply each gate.
    initial = np.array([[math.sqrt(U/(I*w*w)), -math.sqrt(I*U)],
                        [-0.6*math.sqrt(U/(I*w*w)), 0.8*math.sqrt(I*U)]])
    def propagate(z, interval):
        ang = w*interval
        rot = np.array([[math.cos(ang), math.sin(ang)/(I*w)],
                        [-I*w*math.sin(ang), math.cos(ang)]])
        return z @ rot.T
    def trajectory(eta):
        z = eta*initial.copy()
        energy = lambda v: (I*w*w*v[:,0]**2 + v[:,1]**2/I)/2
        ledger = [energy(z)]
        for i in range(2):
            z[:,1] += eta*np.array([hbar, -hbar])
            ledger.append(energy(z))
            if i == 0:
                z = propagate(z, duration)
        return np.array(ledger), z
    ea, xa = trajectory(1); eb, xb = trajectory(-1)
    assert np.array_equal(ea, eb) and np.array_equal(xa, -xb)
    # Excitation energy in the undamped pair above matched initial equilibrium.
    extra = 2*hbar*hbar/I * (1+math.cos(w*duration))
    retention = math.exp(-a*period)
    read_error = d["relative_angle_pre_post_imprecision_each_rad"]
    subvar = (var*(-math.expm1(-2*a*period)) + retention**2*var*read_error**2/(var+read_error**2)
              + read_error**2)
    usable = low-d["maximum_direction_signed_offset_rad"]
    def count(sigma):
        return math.ceil((d["two_sided_99pct_gaussian_z"]*sigma/usable)**2)
    N = count(math.sqrt(subvar))
    sd_single_L = math.sqrt(I*U)
    guard = d["symmetric_angular_guard_thermal_sd"]
    return {"mass_energy_examples":{"delivered_energy_J":E,"case_separation_m":D,
                "housing_translation_abs_m_if_only_energy_dipole_changes":E*D/rest_energy,
                "energy_dipole_J_m":E*D,"complete_system_energy_center_shift_m_in_rest_frame":0},
            "two_endplates":{"inertia_each_kg_m2":I,"read_after_slot_midpoint_s":read_delay,
                "pulse_center_spacing_s":duration,"relative_angle_abs_nominal_rad":value,
                "relative_angle_abs_enclosure_rad":[low,hi],
                "cold_added_energy_both_undamped_over_h_Hz":extra/h,
                "single_rotor_thermal_angular_momentum_sd_over_hbar":sd_single_L/hbar,
                "guard_halfwidth_hbar_including_two_impulses":math.ceil(guard*sd_single_L/hbar)+2,
                "four_prespecified_momentum_checks_tail_union_bound":4*math.erfc(guard/math.sqrt(2)),
                "equal_branch_energy_ledger_max_difference_J":float(np.max(abs(ea-eb))),
                "old_joint_events":records},
            "proposed_resolution":{"bare_relative_angle_thermal_sd_rad":math.sqrt(var),
                 "one_period_subtraction_sd_rad":math.sqrt(subvar),"ready_trials_per_accepted":
                     [1/r["accepted_fraction"] for r in records],
                 "accepted_for_sign_99pct_unsubtracted_Gaussian":count(math.sqrt(var)),
                 "accepted_for_sign_99pct_subtracted_Gaussian":N,
                 "expected_ready_trials_for_subtracted_by_case":[N/r["accepted_fraction"] for r in records]}}


def rounded(v):
    if isinstance(v, dict):return {k:rounded(x) for k,x in v.items()}
    if isinstance(v, list):return [rounded(x) for x in v]
    if isinstance(v,float):return float(format(v, ".11g"))
    return v


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    result=rounded(calculate(read(HERE/"independent_inputs.json")))
    path=HERE/"independent_results.json"
    if args.check:
        if read(path) != result:raise SystemExit("stored independent result differs")
        print("3813 independent center-of-energy and differential torque verified")
    else:
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
