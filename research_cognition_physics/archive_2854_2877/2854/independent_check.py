"""Independent survival, spin transport, moving apparatus and counting audit."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def mu_weights(row):
    _, s13_double, s12, s23 = row["low_ratio_A13_solar_atmospheric"]
    s13 = (1 - math.sqrt(1 - s13_double)) / 2
    phase = np.exp(1j * math.radians(row["low"]["delta_deg"]))
    a = math.sqrt(s12 * (1 - s23))
    b = math.sqrt((1 - s12) * s23 * s13)
    c = math.sqrt((1 - s12) * (1 - s23))
    d = math.sqrt(s12 * s23 * s13)
    return np.array([abs(a + b * phase) ** 2, abs(c - d * phase) ** 2, s23 * (1 - s13)])


def survival(masses, weights, affine_exposure, scale):
    value = 1.0
    for j in range(3):
        for k in range(j):
            gap = (masses[j] - masses[k]) * (masses[j] + masses[k])
            phase = gap * affine_exposure * scale / 4
            value -= 4 * weights[j] * weights[k] * math.sin(phase) ** 2
    return value


def transport(mass, r, u0, momentum, time_wall):
    """Exact ordered 4-spinor product in a piecewise constant test profile."""
    incident = np.array([1., 0., 0., 0.], dtype=complex)
    state = incident.copy()
    previous = None
    integrated = 0
    variation = 0
    commutator = 0
    steps = 32
    for i in range(steps):
        u = u0 + 0.003 * math.sin(2 * math.pi * (i + .5) / steps)
        ell = mass * r * np.exp(.43j)
        diag = ell * math.sqrt(u)
        mix = mass * math.sqrt(1 - r * r)
        m = np.array([[diag.conjugate(), mix], [mix, -diag]])
        p = momentum
        spin = np.block([[p * np.eye(2), m.conj().T], [m, -p * np.eye(2)]])
        square = mass ** 2 * (1 - r * r + r * r * u)
        e = math.sqrt(p * p + square)
        plus = .5 * (np.eye(4) + spin / e)
        delta = square / (e + p)
        dt = time_wall / steps
        pos = np.exp(-1j * delta * dt)
        neg = np.exp(1j * (2 * p + delta) * dt)
        state = pos * (plus @ state) + neg * (state - plus @ state)
        integrated += dt * delta
        if previous is not None:
            variation += np.linalg.norm((spin - previous) / p, 2)
            commutator = max(commutator, np.linalg.norm((spin @ previous - previous @ spin) / p ** 2, 2))
        previous = spin
    err = np.linalg.norm(state - np.exp(-1j * integrated) * incident)
    bound = mass / momentum + variation
    assert err <= bound + 2e-14 and commutator > 0
    return {"trial_norm_error": float(err), "projector_variation_bound": float(bound),
            "nonzero_commutator_relative": float(commutator)}


def run():
    cfg = load(HERE / "inputs.json")
    prev = HERE.parent / "../archive_2824_2842/2825"
    routes = load(prev / "inputs.json")
    row = load(prev / routes["points"])["same_two_tensor_mixed_type_I_and_II"]["delta_minus70"]
    target = load(prev / routes["original_targets"])["targets"]
    beam = load(prev / routes["instrument"])
    heat = load(prev / routes["hot_storage"])["cases"]
    masses = np.array(row["low"]["masses_eV"])
    w = mu_weights(row)
    assert abs(sum(w) - 1) < 2e-14
    r = cfg["r"]
    x = cfg["positions"]
    u = [1 / (1 + math.exp(-2 * (pos - 5))) for pos in x]
    scales = [1 - r*r + r*r*z for z in u]
    energy = cfg["proper_energy_eV"]
    doppler = cfg["doppler"]
    p = energy / doppler
    gamma = (doppler + 1 / doppler) / 2
    speed = (doppler - 1 / doppler) / (doppler + 1 / doppler)
    exposure = cfg["baseline_factor"] * 2 * math.pi / target["dm31_eV2"]
    t_wall = p * exposure
    wall_length = t_wall * cfg["hbar_c_eVm"]
    wall_time = t_wall * cfg["hbar_eVs"]
    proper_separation = doppler * wall_length
    shell_radius = 1e13 * cfg["hbar_c_eVm"]
    travel_bound = (wall_length * cfg["local_polar_time_over_wall_time_max"] + cfg["tube_radial_halfwidth_m"]) / shell_radius
    assert travel_bound < .01
    prob = [survival(masses, w, exposure, z) for z in scales]
    stationary = [survival(masses, w, exposure / doppler, z) for z in scales]
    sign_gap = prob[1] - prob[0]
    eta = beam["relative_momentum_radius"]
    jitter = beam["relative_time_window"]
    rms = cfg["hbar_c_eVm"] * (6/(eta*energy) + 10/energy) + proper_separation*(1+jitter)*eta/(1-eta)
    center_edge = proper_separation * math.tan(cfg["proper_beam_cone_rad"])
    margin = cfg["target_radius_m"] - center_edge
    missed_shell = (rms / margin) ** 2
    assert margin > 0
    phi = (masses[-1]**2 - masses[0]**2) * exposure / 4
    ratio_err = cfg["exposure_ratio_relative_error"]
    phase_err = phi * (ratio_err + (1 + ratio_err) * r*r*cfg["u_tolerance"])
    # Registered under the smooth-profile total variation conditions in the review.
    spin_bound = (masses[-1] / (.99*p)) * (1.1 + r)
    slope = sum(w[j]*w[k]*abs(masses[j]**2-masses[k]**2)*exposure
                for j in range(3) for k in range(j))
    flavor_drift = slope * (ratio_err + (1+ratio_err)*r*r*cfg["u_tolerance"])
    per_site = (flavor_drift + cfg["integrated_noncommon_hamiltonian_norm"] + spin_bound
                + cfg["flavor_source_read_abs_error"] + missed_shell)
    gains = {h["history"]: 1 - 2*h["flag"] for h in heat}
    gainerr = cfg["thermal_gain_readout_absolute_error"]
    normerr = cfg["relative_normalization_error"]
    falseerr = cfg["thermal_false_subtraction_after_normalization"]
    lower_heat = {h: g * (sign_gap - 2*per_site) - 2*(gainerr+normerr+falseerr) for h,g in gains.items()}
    assert sign_gap > 2*per_site and min(lower_heat.values()) > 0
    mch = cfg["m_pion_GeV"]
    mmu = cfg["m_mu_GeV"]
    rest_nu = (mch*mch-mmu*mmu) / (2*mch)
    pion_d = (energy*1e-9) / rest_nu
    pion_gamma = (pion_d + 1/pion_d) / 2
    pion_velocity = (pion_d - 1/pion_d) / (pion_d + 1/pion_d)
    pion_wall_gamma = (doppler/pion_d + pion_d/doppler)/2
    early = -math.expm1(-cfg["pion_decay_window_wall_s"] / (cfg["pion_lifetime_s"]*pion_wall_gamma))
    def cone_fraction(theta):
        deficit = 2 * math.sin(theta/2)**2
        return .5*deficit*(1+pion_velocity)/(1-pion_velocity+pion_velocity*deficit)
    max_single_centroid = cone_fraction(eta) * early
    open_frac = cone_fraction(cfg["proper_beam_cone_rad"]) * early
    cc_lo = -math.expm1(-cfg["target_column_g_cm2"] * 6.02214076e23 * cfg["weak_per_nucleon_cm2"]) * cfg["cc_and_track_efficiency_min"]
    q = cfg["source_open_fraction_min"] * cfg["target_tag_given_incident_min"]
    count = q * cfg["pion_per_window_per_wall"]
    assert open_frac > cfg["source_open_fraction_min"] > max_single_centroid
    assert cc_lo >= cfg["target_tag_given_incident_min"]
    # Raw false triggers up to .05 of the flux normalization, irrespective of their signs.
    log_tail = math.log(2 / cfg["one_statistics_failure"])
    delta_stat = 2 * log_tail / (3 * count) + math.sqrt(2.1*log_tail/count + (2*log_tail/(3*count))**2)
    half = {h: (g*per_site+gainerr+normerr+falseerr+delta_stat)/(1-normerr) for h,g in gains.items()}
    weak_both = {h: g*sign_gap-2*half[h] for h,g in gains.items()}
    flat_gap = {h: g*sign_gap-4*half[h] for h,g in gains.items()}
    assert min(flat_gap.values()) > 0
    iron_kg = (2 * cfg["instrument_copies_per_wall"] * math.pi * cfg["target_radius_m"]**2
               * cfg["target_length_m"] * cfg["target_density_kg_m3"])
    target_cost = iron_kg * gamma * cfg["kg_GeV"]
    return {"mixing_mu_probabilities": w.tolist(), "profile_u": u, "normal_mu_survival": prob,
            "survival_gap": sign_gap, "stationary_same_length_gap": stationary[1]-stationary[0],
            "wall_null_distance_m": wall_length, "wall_flight_s": wall_time,
            "local_head_elapsed_s": wall_time/gamma, "matched_clock_stamp_difference_s": wall_time*doppler,
            "simultaneous_head_distance_wall_m": proper_separation/gamma, "head_travel_wall_m": wall_length*speed,
            "causal_radial_clearance_used_Rc": travel_bound, "packet_rms_m": rms,
            "outer_ray_centroid_offset_m": center_edge, "inclusive_missed_tail_upper": missed_shell,
            "ordered_dirac": [transport(masses[-1],r,z,p,t_wall) for z in u],
            "spin_general_bound_on_norm": spin_bound, "phase_norm_scale": phi, "phase_norm_bound": phase_err,
            "scalar_exposure_probability_lipschitz": slope, "per_site_probability_error": per_site,
            "old_heat_gain": gains, "signed_heat_gap_before_statistics_lower": lower_heat,
            "pion_gamma_at_station": pion_gamma, "pion_gamma_wall": pion_wall_gamma,
            "angular_and_early_fraction": open_frac, "single_fixed_direction_fraction_upper": max_single_centroid,
            "target_CC_tag_min_from_column": cc_lo, "opportunities_normalization": q,
            "expected_normalization_events_min": count, "individual_signed_mean_stat_error_normalized": delta_stat,
            "two_site_weak_gap_after_statistics": weak_both, "minimum_separation_from_flat_interval": flat_gap,
            "two_sets_boosted_iron_energy_GeV": target_cost}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = run()
    path = HERE / "independent_results.json"
    if args.write:
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.check or not args.write:
        if report != load(path):
            raise ValueError("Independent reconstruction disagrees with the stored result")
    print("2854 independent calculations passed")
