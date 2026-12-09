"""3696: finite residue readout and partner transfer on the original three modes."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def entropy(probabilities):
    return -sum(p * math.log(p) for p in probabilities if p > 0)


def total_residue_probability(z, modulus, residue):
    x = z**modulus
    linear = modulus * (2 * residue + 3) / 2
    quadratic = modulus**2 / 2
    constant = (residue + 1) * (residue + 2) / 2
    tail_factor = x * (constant / (1-x) + linear / (1-x)**2
                       + quadratic * (1+x) / (1-x)**3)
    scale = (1-z)**3 * z**residue
    return scale * (constant + tail_factor), tail_factor / (constant + tail_factor)


def preparation_report(accepted, good, contamination, error, samples):
    conservative_fidelity = max(0, (good-error)/(accepted+error))
    return {
        "ideal_acceptance": accepted,
        "ideal_conditional_target_infidelity": contamination,
        "ideal_correct_output_per_exposure": good,
        "expected_accepts_in_registered_exposures": samples * accepted,
        "minimum_acceptance_with_flag_error": max(0, accepted-error),
        "minimum_correct_output_per_exposure_with_flag_error": max(0, good-error),
        "conservative_conditional_fidelity_with_flag_error": conservative_fidelity,
    }


def temperature_report(cfg, device, temperature, frequency, lifetime):
    kbt = device["Boltzmann_J_per_K"] * temperature
    quantum = device["Planck_Js"] * frequency
    z = math.exp(-quantum/kbt)
    m = cfg["total_number_modulus"]
    total = [total_residue_probability(z,m,r)[0] for r in range(m)]
    one_mode = [(1-z) * z**r / (1-z**m) for r in range(m)]
    sector = [(1-z)**3 * z**n * math.comb(n+2,2) for n in range(160)]
    np.testing.assert_allclose([sum(sector[r::m]) for r in range(m)], total, rtol=2e-13)
    np.testing.assert_allclose(sum(total), 1, atol=1e-14)
    vacuum = (1-z)**3
    exactly_one = 3*vacuum*z
    vacuum_accept, vacuum_contamination = total_residue_probability(z,m,0)
    local_accept = 3*one_mode[1]*one_mode[0]**2
    local_contamination = -math.expm1(3*math.log1p(-z**m))
    error = cfg["full_classification_error_probability_upper"]
    samples = cfg["matched_trials_per_temperature"]
    vacuum_flag_entropy = entropy([vacuum_accept, 1-vacuum_accept])
    location_entropy = entropy([1-local_accept]+[local_accept/3]*3)
    target_mean = math.expm1(-math.log1p(-error)/3)
    mean = z/(1-z)
    extra_wait = max(0, lifetime*math.log(mean/target_mean))
    return {
        "temperature_K": temperature,
        "thermal_population_ratio": z,
        "thermal_B_mean_excitations": z/(1-z),
        "thermal_B_mean_energy_above_vacuum_J": quantum*z/(1-z),
        "blind_three_mode_vacuum_fidelity": vacuum,
        "total_modulo_vacuum": preparation_report(
            vacuum_accept,vacuum,vacuum_contamination,error,samples),
        "local_modulo_known_excitation": preparation_report(
            local_accept,exactly_one,local_contamination,error,samples),
        "total_only_one_residue_accepted_known_target_fidelity_upper":
            exactly_one/(3*total[1]),
        "ideal_classical_memory_reversible_minimum_J_per_exposure": {
            "vacuum_binary_flag": kbt*vacuum_flag_entropy,
            "all_total_residues": kbt*entropy(total),
            "resolved_accept_and_three_location_tags": kbt*location_entropy,
            "all_three_mode_residues": 3*kbt*entropy(one_mode),
        },
        "thermal_B_storage_fidelity_as_a_blank": 1-z,
        "extended_cold_contact_for_three_mode_vacuum_error_budget": {
            "duration_s": extra_wait,
            "vacuum_fidelity": (1+mean*math.exp(-extra_wait/lifetime))**(-3),
            "three_mode_heat_discharged_J": 3*quantum*mean*(-math.expm1(-extra_wait/lifetime)),
        },
    }


def verify_exchange_matrix():
    # Check all transitions in fixed-total-occupation sectors, including hot targets.
    for total in range(1,12):
        counts = np.arange(total+1)
        links = np.sqrt((counts[:-1]+1)*(total-counts[:-1]))
        generator = total*np.eye(total+1) - np.diag(links,1) - np.diag(links,-1)
        eigenvalues, basis = np.linalg.eigh(generator)
        unitary = (basis*np.exp(-0.5j*np.pi*eigenvalues)) @ basis.T
        np.testing.assert_allclose(unitary, np.fliplr(np.eye(total+1)), atol=3e-14)


def matched_mechanical_readout(device, swap, thermal, frequency, duration, survival):
    previous = read(HERE/"../3692/results.json")
    witness = read(HERE/"../3695/results.json")
    window = swap["force_gate_after_swap_s"]
    window_over_lifetime = window/swap["common_population_lifetime_s"]
    x = window_over_lifetime
    average = survival*(-math.expm1(-x))/x
    mean_later_survival = 2*survival*(-math.expm1(-x) - x*math.exp(-x))/x**2
    k = device["lambda"]
    rate = swap["swap_rate_Hz"]
    quantum = device["Planck_Js"]*frequency
    force_per_slope = -(quantum/device["length_unit_m"])*4*k/(1+4*k)*1e18
    occupations = [item["thermal_B_mean_excitations"] for item in thermal]
    delta_n = occupations[1]-occupations[0]
    rows = []
    for index,(alpha,beta) in enumerate(device["candidate_alpha_beta"]):
        force = force_per_slope*(alpha+3*beta)
        matched = force*average
        np.testing.assert_allclose(matched,witness["rows"][index]["one_quantum_force_boxcar_minus_purged_blank_aN"])
        total_430 = alpha*previous["force_per_alpha_aN"] + beta*previous["force_per_beta_aN"]
        rows.append({
            "alpha_beta": [alpha,beta],
            "injection_minus_matched_thermal_blank_aN": matched,
            "old_B_mean_force_boxcar_cold_hot_aN": [n*matched for n in occupations],
            "old_B_rms_fluctuation_boxcar_cold_hot_aN": [
                abs(force)*math.sqrt(n*mean_later_survival + (n*average)**2)
                for n in occupations],
            "old_B_rms_fluctuation_at_swap_cold_hot_aN": [
                abs(force)*math.sqrt(survival*n*(1+survival*n)) for n in occupations],
            "common_427_plus_old_B_boxcar_force_hot_minus_cold_aN":
                total_430 - (3-average)*delta_n*force,
        })
    def energy_during_gate(n, input_occupation, a_occupation):
        work = (1-survival)*device["Planck_Js"]*rate*(n+a_occupation)
        lost_bare = (1-survival)*quantum*(n+input_occupation)
        return {"net_switch_work_J":work,"bare_energy_lost_J":lost_bare,
                "heat_to_zero_temperature_loss_ports_J":lost_bare+work}
    return {
        "window_average_survival":average,
        "energy_427_plus_old_B_boxcar_hot_minus_cold_J":
            previous["Q_clamped_J"]-(3-average)*delta_n*quantum,
        "old_B_energy_boxcar_cold_hot_J":[n*quantum*average for n in occupations],
        "exchange_control": {
            "gate_duration_s":duration,
            "Bell_injection_cold_hot":[energy_during_gate(n,1,0.5) for n in occupations],
            "two_vacua_matched_blank_cold_hot":[energy_during_gate(n,0,0) for n in occupations],
        },
        "windings":rows,
    }


def calculate():
    cfg = read(HERE/"inputs.json")
    device = read(HERE/cfg["thermal_device"])
    swap = read(HERE/cfg["transfer_device"])
    assert device["cells_per_axis"] == 6
    for mode in swap["modes"].values():
        assert sorted(mode) == [0,3,3]
    v = 4
    frequency = device["f0_Hz"] * math.sqrt(2*v*(1+device["lambda"]*v))
    duration = 1/(4*swap["swap_rate_Hz"])
    survival = math.exp(-duration/swap["common_population_lifetime_s"])
    visibility = swap["relative_phase_visibility"]
    verify_exchange_matrix()
    thermal = [temperature_report(cfg,device,t,frequency,swap["common_population_lifetime_s"])
               for t in device["temperatures_K"]]
    return {
        "round": 3696,
        "selected_frequency_Hz": frequency,
        "thermal_supply": thermal,
        "matched_thermal_B_mechanical_readout": matched_mechanical_readout(
            device,swap,thermal,frequency,duration,survival),
        "unheralded_original_partner_transfer": {
            "registered_full_exposures": cfg["matched_trials_per_temperature"],
            "swap_duration_s": duration,
            "all_events_counted": True,
            "survival_probability": survival,
            "loss_probability": 1-survival,
            "conditional_on_survival_Bell_fidelity": (1+visibility)/2,
            "unconditional_Bell_fidelity": survival*(1+visibility)/2,
            "expected_original_excitations_remaining_in_RB_in_registered_exposures":
                cfg["matched_trials_per_temperature"]*survival,
        },
    }


def assert_matches(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            assert_matches(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for a,b in zip(actual,saved):
            assert_matches(a,b)
    else:
        np.testing.assert_allclose(actual,saved,rtol=5e-12,atol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        assert_matches(result,read(HERE/"results.json"))
        print("3696 residue aliases, thermal memory and full-sector SWAP checks passed")
    else:
        print(json.dumps(result,ensure_ascii=False,indent=2))
