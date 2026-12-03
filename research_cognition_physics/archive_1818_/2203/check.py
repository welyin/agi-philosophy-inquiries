"""Reconstruct the mass ratio with one visible ion, check isospectral alternatives."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def response(stiffness, masses, z):
    return np.linalg.inv(stiffness - z * np.diag(masses))


def reconstruct(low, high, zero, z, ratio):
    return (zero-low) * (high-zero) / ((zero-z)*ratio)**2


def calculate():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    low, high = np.square(cfg["Ca40_Ca40H_stray_trap_measured_mhz"])
    zero = low + cfg["design_zero_placement_fraction"] * (high-low)
    square_coupling = (zero-low)*(high-zero)
    z_values = np.square(cfg["design_interrogations_MHz"])
    samples = []
    self_response = []
    for mass_ratio in cfg["idealized_demo_mass_ratios"]:
        masses = np.array([1., mass_ratio])
        spring = np.array([[low+high-zero, -np.sqrt(square_coupling*mass_ratio)],
                           [-np.sqrt(square_coupling*mass_ratio), mass_ratio*zero]])
        modes = spring / np.sqrt(np.outer(masses, masses))
        np.testing.assert_allclose(np.linalg.eigvalsh(modes), [low,high])
        assert abs(response(spring, masses, zero)[0,0]) < 1e-13
        ratios, selfs = [], []
        for z in z_values:
            chi = response(spring, masses, z)
            local = chi[0,0]
            common = chi[0].sum()
            measured = common / local - 1
            np.testing.assert_allclose(reconstruct(low,high,zero,z,measured), mass_ratio)
            ratios.append(measured)
            selfs.append(local)
        np.testing.assert_allclose((zero-z_values)*ratios, zero*ratios[0])
        samples.append({"mass_ratio":mass_ratio, "signed_extra_response":np.round(ratios,10).tolist(),
                        "predicted_common_to_local_ratio_at_0p6_MHz":round(1+ratios[-1],10)})
        self_response.append(selfs)
    np.testing.assert_allclose(*self_response)
    diff_min_hz = (np.array(cfg["Ca40_Ca40H_stray_trap_measured_mhz"])
                   - cfg["Ca40_Ca40H_calculated_no_stray_mhz"])*1e6
    diff_test_hz = (np.array(cfg["Ca40_Ca43_measured_mhz"])
                    - cfg["Ca40_Ca43_calculated_no_stray_mhz"])*1e6
    u = json.loads((HERE / cfg["legacy_units"]).read_bytes())["units"]
    h_eVs = float(u["h_J_s"]) / float(u["elementary_charge_C"])
    unit = float(u["u_c2_eV"][0])
    ma, mm = cfg["nominal_mass_numbers_for_scale_only"]
    fractional = h_eVs*np.array(cfg["low_high_molecular_transition_Hz"])/(mm*unit)
    atom = h_eVs*cfg["atomic_transition_Hz"]/(ma*unit)
    highest_frequency_hz = np.sqrt(high)*1e6
    max_shift_hz = highest_frequency_hz*fractional/2
    threshold = np.sqrt(1 - 1/(2*.78**2))
    overlap = np.sqrt(1-threshold**2)
    np.testing.assert_allclose(.78*overlap, 1/np.sqrt(2))
    return {"data_minus_ideal_reference_Hz":{"Ca40H":np.rint(diff_min_hz).astype(int).tolist(),
                                             "Ca43":np.rint(diff_test_hz).astype(int).tolist()},
            "actual_center_ideal_shape_statistic":round((high-low)/(high+low),10),
            "candidate_anti_resonance_MHz_not_measured":round(float(np.sqrt(zero)),10),
            "same_self_response_candidates":samples,
            "low_high_molecular_fractional_inertial_changes_if_mass_energy":
                [float(f"{v:.8g}") for v in fractional],
            "atomic_fractional_inertial_change_if_mass_energy":float(f"{atom:.8g}"),
            "fixed_stiffness_max_first_order_upper_mode_shift_Hz_low_and_high":
                [float(f"{v:.8g}") for v in max_shift_hz],
            "low_code_max_equal_prior_path_guess_to_retain_2202_contrast_certificate":
                round(float((1+threshold)/2),9)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    read = calculate()
    if parser.parse_args().check:
        assert read == json.loads((HERE/"results.json").read_bytes())
        print("2203 verified one-visible-ion inertia, indistinguishable local curves and a held-out common-force response")
    else:
        print(json.dumps(read, indent=2))
