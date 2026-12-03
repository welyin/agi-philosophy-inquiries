"""First registered arrivals on two material rails following independent dimer calibration."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def hamiltonian(key):
    outer = math.sqrt(3) / 2
    return np.diag([outer, key, outer], 1) + np.diag([outer, key.conjugate(), outer], -1)


def instrument(key):
    energies, frame = np.linalg.eigh(hamiltonian(key))
    unitary = (frame * np.exp(-.5j * math.pi * energies)) @ frame.conj().T
    state = unitary[:, 0].copy()
    early = state[-1]
    state[-1] = 0
    state = unitary @ state
    late = state[-1]
    state[-1] = 0
    channels = np.array([early, late])
    miss = np.vdot(state, state).real
    assert abs(np.sum(abs(channels)**2) + miss - 1) < 5e-14
    assert abs(late - ((unitary @ unitary)[3, 0] - unitary[3, 3] * early)) < 2e-14
    return channels, float(miss), float(abs((unitary @ unitary)[3, 0])**2)


def analyze(keys):
    records = [instrument(k) for k in keys]
    amplitudes = np.array([r[0] for r in records]).T
    probs = abs(amplitudes)**2
    bounds = probs.min(axis=1)
    for k, bound in zip(amplitudes, bounds):
        recovery = np.diag(math.sqrt(bound) / k)
        assert np.linalg.norm(recovery, 2) <= 1 + 1e-12
        assert np.linalg.norm(recovery @ np.diag(k) - math.sqrt(bound)*np.eye(2)) < 2e-14
    return {
        "probabilities_early_late_timeout_for_each_rail": [
            [float(probs[0, j]), float(probs[1, j]), records[j][1]] for j in range(2)],
        "end_population_without_early_detector": [r[2] for r in records],
        "exact_heralded_qubit_probability": float(bounds.sum()),
        "bell_joint_overlap_bin_phase_corrected": float(np.sum(abs(amplitudes).sum(axis=1)**2)/4),
        "bell_joint_overlap_with_original_receiver_signs": float(np.sum(abs(amplitudes.sum(axis=1))**2)/4),
        "bell_joint_overlap_random_independent_sign": float(probs.sum()/4),
        "one_rung_received_for_rail": [float(x) for x in probs.sum(axis=0)]
    }


def dimer_force_tomography(strain, susceptibility, phase):
    # Same source/receiver phase reference; four fixed states, not instantaneous eigenstates.
    eta = phase / strain
    grid, weights = np.polynomial.legendre.leggauss(18)
    states = [np.array([1, x])/math.sqrt(2) for x in [1, -1, 1j, -1j]]
    gain = 0j
    for node, weight in zip(grid, weights):
        q = strain*(1 + node)/2
        key_derivative = np.exp(1j*eta*q)*(-susceptibility + 1j*eta*(1-susceptibility*q))
        force = -np.array([[0, key_derivative], [key_derivative.conjugate(), 0]])
        fxp, fxm, fyp, fym = [np.vdot(v, force @ v).real for v in states]
        gain += weight * strain / 4 * ((fxm-fxp) + 1j*(fyp-fym))
    result = 1 + gain
    assert abs(result - (1-susceptibility*strain)*np.exp(1j*phase)) < 2e-13
    return result


def calculate():
    c = read("inputs.json")
    old = read(c["wire_result"])
    bare = read(c["wire_input"])
    cell = read(c["cell_result"])["heat_unit_from_actual_1857_conditioned_six"]
    rung = old["delivered_line"]
    g = bare["coupling_over_gap"] * rung
    p = old["relay_excited_probability"]
    strain = c["comparison_strain"]
    nu = c["rail_susceptibilities"]
    angle = c["allowed_controlled_competitor_phase_at_comparison"]
    kg_time = (read(c["action_dictionary"])["action_length_squared"] /
               read(c["geometry_fixture"])["new_static_fixture"]["geometry_length_per_KG_energy"])
    tau = math.pi/(2*g)
    assert abs(2*tau - old["first_mirror_time"]) < 2e-5
    measured = [dimer_force_tomography(strain, s, 0) for s in nu]
    competing = [measured[0], dimer_force_tomography(strain, nu[1], angle)]
    base = analyze([1., 1.])
    deform = analyze(measured)
    sign = analyze(competing)
    assert np.max(abs(np.array(base["probabilities_early_late_timeout_for_each_rail"])[0]
                      - np.array([1/8, 49/64, 7/64]))) < 2e-14
    assert np.allclose(deform["probabilities_early_late_timeout_for_each_rail"],
                       sign["probabilities_early_late_timeout_for_each_rail"], rtol=0, atol=2e-14)
    contract = c["qualified_error_contract"]
    dh = contract["central_complex_key_error_over_g"] + contract["other_hamiltonian_spectral_error_over_g"]
    dt = contract["per_gate_clock_action_error"]
    hmax = max(np.linalg.norm(hamiltonian(k), 2) for k in [1, *measured, *competing])
    per = (math.pi/2 + dt)*dh + dt*hmax
    tv = 2*(per + contract["per_gate_detector_half_diamond"]) + contract["entire_exposure_unflagged_loss_probability"]
    clock = tau*kg_time
    span = c["clamped_span_L0_at_zero"]
    stiffness = c["spring_generalized_stiffness_over_g"]
    assert clock > 2*span*(1+strain)
    assert abs(base["one_rung_received_for_rail"][1] -
               deform["one_rung_received_for_rail"][1]) > 2*tv
    return {"derived_from_frozen_material": {"gap_KG": rung, "g_KG":g,
            "four_relay_rest_energy_KG": 4*old["native_energies"][0], "four_cooled_acceptance_given_four_units": (1-p)**4,
            "mean_44_parents_for_four_sequentially_banked_cold_relays":
                4/(cell["single_gap_heat_unit_given_actual_two_four_parents"]*(1-p)),
            "one_paid_rung_per_raw_source_trial":old["original_trial_mean"]/rung,
            "one_clock_interval_in_KG_natural_time":tau,"one_clock_interval_L0_over_c":clock},
            "mechanical_readouts":{"clock_echo_baseline_and_strained_L0_over_c":[2*span, 2*span*(1+strain)],
            "central_dimer_splittings_over_g_at_strain":[2*abs(k) for k in measured],
            "in_phase_strain_work_difference_over_g_on_rail_one":-2*nu[1]*strain,
            "spring_stored_energy_over_g": stiffness*strain**2/2,
            "max_real_rail_one_displacement_if_unclamped_in_linear_static_law":nu[1]/stiffness,
            "force_reconstructed_keys_over_g":[[float(k.real),float(k.imag)] for k in measured+competing]},
            "baseline":base,"deformed":deform,"phase_reversed_same_spectrum":sign,
            "finite_control":{"per_interval_unitary_norm_bound":float(per), "full_record_TV_bound":float(tv),
            "deadline_separation_after_both_error_budgets":abs(deform["one_rung_received_for_rail"][1]-
                  base["one_rung_received_for_rail"][1])-2*tv}}


def canonical(value):
    if isinstance(value, dict):
        return {k:canonical(v) for k,v in value.items()}
    if isinstance(value, list):
        return [canonical(v) for v in value]
    if isinstance(value, float):
        return 0.0 if abs(value)<1e-13 else float(f"{value:.11g}")
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = canonical(calculate())
    contents = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.check:
        assert result == read("results.json"), "Stored results differ"
    else:
        (HERE/"results.json").write_text(contents, encoding="utf-8")
    print("1879 verified", hashlib.sha256(contents.encode()).hexdigest()[:12])
