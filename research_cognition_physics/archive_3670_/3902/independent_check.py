"""Project the reported root load onto the actual measured tip coordinate."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def mode_functions():
    # Positive first root of the clamped-free boundary condition.
    beta = 1.875
    for _ in range(4):
        c, s = math.cos(beta), math.sin(beta)
        ch, sh = math.cosh(beta), math.sinh(beta)
        beta -= (1 + c * ch) / (c * sh - s * ch)
    ratio = (math.cosh(beta) + math.cos(beta)) / (math.sinh(beta) + math.sin(beta))

    def raw(z):
        y = beta * np.asarray(z)
        return np.cosh(y) - np.cos(y) - ratio * (np.sinh(y) - np.sin(y))

    normalizer = raw(1.0)

    def slope(z):
        y = beta * np.asarray(z)
        return beta * (np.sinh(y) + np.sin(y) - ratio * (np.cosh(y) - np.cos(y))) / normalizer

    return beta, lambda z: raw(z) / normalizer, slope


def integrate(fn, order):
    z, w = np.polynomial.legendre.leggauss(order)
    return float(np.dot(w, fn((z + 1) / 2)) / 2)


def run(c):
    length = c["L_m"]
    ell = c["diffusion_length_m"]
    q = c["quality_factor"]
    omega = 2 * math.pi * c["thermal_resonance_Hz"]
    k = c["published_spring_N_per_m"]
    beam_mass = c["density_kg_per_m3"] * length * c["area_m2"]
    beta, phi, slope = mode_functions()
    modal_mass_fraction = integrate(lambda z: phi(z) ** 2, 48)
    assert math.isclose(modal_mass_fraction, 0.25, rel_tol=1e-12)
    assert math.isclose(phi(1), 1) and abs(phi(0)) < 1e-15 and abs(slope(0)) < 1e-15
    static_k = 3 * beam_mass * omega**2 / beta**4
    modal_k = beam_mass * modal_mass_fraction * omega**2
    noise = math.sqrt(4 * c["kB_J_per_K"] * c["temperature_K"] * k / (omega * q))
    applied_flux = c["reference_estimated_spin_flux_J_per_m2"] * (
        c["tested_heater_current_A"] / c["reference_heater_current_A"]
    ) ** 2
    # Both realizations use exactly the same integrated torque, taking the SI's L >> ell limit.
    tau = c["area_m2"] * applied_flux
    root_location = ell / 2
    root_force = tau / root_location
    root_projection = phi(root_location / length)
    point_generalized = root_force * root_projection
    attenuation = ell / length
    density = lambda z: np.exp(-z / attenuation) / (attenuation * (-math.expm1(-1 / attenuation)))
    assert math.isclose(integrate(density, 64), 1.0, rel_tol=1e-12)
    avg_slope = integrate(lambda z: density(z) * slope(z), 64)
    assert math.isclose(avg_slope, integrate(lambda z: density(z) * slope(z), 48), rel_tol=1e-11)
    couple_generalized = tau * avg_slope / length
    assert point_generalized <= tau * phi(attenuation) / ell <= tau / length
    return {
        "first_mode_beta": beta,
        "source_stiffness_reconstructed_N_m": static_k,
        "tip_modal_stiffness_N_m": modal_k,
        "modal_vs_published_noise_ratio": math.sqrt(modal_k / k),
        "published_normalization_force_ASD_N_sqrtHz": noise,
        "equivalent_bandwidth_of_published_minimum_Hz": (c["published_min_force_N"] / noise) ** 2,
        "unrelaxed_flux_fraction_at_beam_end": math.exp(-length / ell),
        "estimated_total_torque_Nm_at_test_current": tau,
        "SI_point_load_distance_m": root_location,
        "SI_point_force_N": root_force,
        "modal_weight_at_point": root_projection,
        "tip_equivalent_force_N_point": point_generalized,
        "tip_equivalent_force_N_distributed_couple": couple_generalized,
        "distributed_couple_to_point_ratio": couple_generalized / point_generalized,
        "same_sign_transverse_force_bound_entire_beam_N": tau / length,
        "same_sign_transverse_force_bound_first_diffusion_length_N": tau * phi(attenuation) / ell,
        "tip_point_force_threshold_applied_at_root_N_1Hz": noise / root_projection,
        "ASD_threshold_SNR1_bandwidth_Hz_point": (point_generalized / noise) ** 2,
        "ASD_threshold_SNR1_bandwidth_Hz_couple": (couple_generalized / noise) ** 2,
        "on_resonance_tip_response_point_m_exact_uniform_mode": q * point_generalized / modal_k,
        "on_resonance_tip_response_couple_m_exact_uniform_mode": q * couple_generalized / modal_k
    }


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))
    results = {key: float(f"{value:.11g}") for key, value in run(data).items()}
    fixed = HERE / "independent_results.json"
    if args.write:
        fixed.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    else:
        assert results == json.loads(fixed.read_text(encoding="utf-8"))
    print("3902 first-mode load projection, noise and competing torque distributions checked")


if __name__ == "__main__":
    main()
