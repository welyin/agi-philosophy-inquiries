"""Reconstruct three cyclotron ratios and two independently published calorimetric endpoints."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PPB = 1e-9


def product_ppb(a, b):
    return a + b + PPB * a * b


def calculate(data):
    ratios = data["source_ratios_minus_one_ppb"]
    energies = data["energies_eV"]
    setup = data["setup"]
    ground, dg = ratios["Os29_over_Re29_ground_preliminary"]
    upper, du = ratios["Os29_over_Re29_excited_preliminary_held_out"]
    transition, dt = ratios["Re29_ground_over_excited_published"]
    expected = product_ppb(ground, transition)
    support = [upper - du - product_ppb(ground + dg, transition + dt),
               upper + du - product_ppb(ground - dg, transition - dt)]
    e, de = energies["Re29_electronic_gap_inertial"]
    os, dos = energies["isoelectronic_Os30_gap_inertial"]
    charge_ratio = (setup["Os_Z"]/setup["Re_Z"])**2
    mass, dm = energies["Re29_minus_Os29_ionic_mass_times_c2"]
    bind, db = energies["difference_of_positive_29_electron_removal_costs_Os_minus_Re"]
    neutral, d_neutral = energies["published_neutral_Q"]
    assert math.isclose(mass + bind, neutral)
    assert support[0] < 0 < support[1]
    assert upper - du > ground + dg
    predicted = {}
    for host in ("metallic_Re_endpoint_stat_sys", "AgReO4_endpoint_stat_sys"):
        measured, stat, sys = energies[host]
        box = stat + sys + dm + db
        predicted[host] = {
            "observed_minus_neutral_Q_eV": measured - neutral,
            "residual_box_one_quoted_width_each_eV": [measured-neutral-box, measured-neutral+box],
            "quadrature_width_if_uncorrelated_using_published_Q_eV": math.hypot(stat, sys, d_neutral),
            "empirical_removal_plus_host_eV": measured - mass,
            "spurious_excited_fraction_if_removal_ignored": (measured - mass)/e
        }
    freq = setup["cyclotron_frequency_Hz_approx"]
    shift_hz = -freq*transition*PPB/(1+transition*PPB)
    joule = e*setup["e_J_per_eV_exact"]
    reference_mass_energy = setup["reference_ion_mass_u_for_recoil_only"]*setup["u_c2_eV_approx"]
    recoil = e**2/(2*(reference_mass_energy+e))
    theory_lo, theory_hi = energies["Re_electronic_gap_Quanty_range"]
    return {
        "cyclotron_three_ratios": {
            "predicted_high_minus_one_ppb": expected, "observed_minus_one_ppb": upper,
            "residual_ppb": upper-expected, "residual_box_ppb": support,
            "derived_split_using_only_cross_element_ratios_ppb": (upper-ground)/(1+ground*PPB),
            "quadrature_width_if_no_covariances_ppb": math.hypot(du, dg*(1+transition*PPB), dt*(1+ground*PPB)),
            "one_line_fails_even_at_independent_halfwidth_multipliers": (upper-ground)/(dg+du),
            "excited_minus_ground_Hz_nominal": shift_hz,
            "phase_lag_turns_for_40s_free_orbit_nominal": shift_hz*setup["phase_accumulation_s"]
        },
        "mass_vs_internal_electronic_calculation": {
            "ratio_to_Quanty_box": [(e-de)/theory_hi, (e+de)/theory_lo],
            "Z_squared_heuristic_Os_eV": e*charge_ratio,
            "Os_observed_minus_heuristic_eV": os-e*charge_ratio,
            "Os_minus_Re_box_eV": [os-dos-(e+de), os+dos-(e-de)]
        },
        "neutral_ground_state_Q_eV": neutral,
        "charge_correction_faked_by_unresolved_fraction": bind/e,
        "if_half_excited_omitting_removal_eV": mass+e/2,
        "calorimetry": predicted,
        "silver_minus_metal_endpoint_eV": energies["AgReO4_endpoint_stat_sys"][0]-energies["metallic_Re_endpoint_stat_sys"][0],
        "conditional_energy_delivery": {
            "mass_change_kg_if_E_equals_mc2": joule/setup["c_m_per_s_exact"]**2,
            "free_radiative_transition_frequency_Hz_before_recoil": joule/setup["h_J_s_exact"],
            "single_photon_rest_frame_recoil_eV_approx": recoil
        }
    }


def verify(actual, stored):
    if isinstance(actual, dict):
        assert actual.keys() == stored.keys()
        for key in actual:
            verify(actual[key], stored[key])
    elif isinstance(actual, list):
        assert len(actual) == len(stored)
        for x, y in zip(actual, stored):
            verify(x, y)
    else:
        assert math.isclose(actual, stored, rel_tol=1e-12, abs_tol=1e-45), (actual, stored)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    target = HERE/"results.json"
    if parser.parse_args().check:
        verify(result, json.loads(target.read_text(encoding="utf-8")))
        print("3534: electronic-state ratio closure, independent calorimetry and state-label ambiguity verified")
    else:
        target.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
