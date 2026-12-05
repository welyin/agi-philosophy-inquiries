"""Local ADM tests and a nonlinear barrier for a compensated initial slice."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8-sig"))


def relative_power_change(delta, power):
    return max(math.expm1(power * math.log1p(delta)),
               -math.expm1(power * math.log1p(-delta)))


def run():
    spec = read("inputs.json")
    beam, experiment = read(spec["beam_inputs"]), read(spec["beam_results"])
    wall = read(spec["wall_inputs"])
    geometry, counters = read(spec["geometry_results"]), read(spec["geometry_inputs"])
    gc = spec["G_SI"] / spec["speed_m_s"] ** 2
    core = experiment["wall_radius_m"]
    gamma = experiment["fixed_common_material_clock"]["source_detector_gamma"]
    beta = math.sqrt(1 - gamma ** -2)
    iron_lab = beam["target_density_kg_m3"] * gamma ** 2
    number = 2 * beam["instrument_copies_per_wall"]
    proper_mass_per_target = (beam["target_density_kg_m3"] * math.pi
                              * beam["target_radius_m"] ** 2 * beam["target_length_m"])
    one_set_lab_mass = number * gamma * proper_mass_per_target
    target_energy = one_set_lab_mass * beam["kg_GeV"]
    assert math.isclose(target_energy, experiment["target_energy_wall_GeV"], rel_tol=1e-14)
    inward = spec["comparison_inner_mass_ratio_coefficient"]
    outward = spec["comparison_outer_mass_over_core_radius"]
    assert spec["old_core_compactness_upper"] <= inward
    assert 1.15875 * spec["old_core_compactness_upper"] + geometry["added_mu_high_case_upper"] + .01 < outward
    # psi0 is areal radius divided by isotropic radius, then square-rooted.
    log_psi = inward / (8 * (1 - inward) ** 1.5) + outward / (4 * (1 - outward) ** 1.5)
    base_bound = math.exp(log_psi)
    eta0 = 1 - math.exp(-log_psi)
    cap = spec["fixed_point_test_ball_radius"]
    total_mass = 2 * one_set_lab_mass
    density_isotropic_bound = 2 * iron_lab * base_bound ** 6
    equivalent_ball_m = (3 * total_mass / (4 * math.pi * density_isotropic_bound)) ** (1 / 3)
    added_potential = .75 * gc * total_mass / equivalent_ball_m
    vev_over_planck = wall["scalar_radial_vev_GeV"] / wall["planck_energy_GeV"]
    potential_piece = (math.pi * 18 * vev_over_planck ** 2
                       * spec["scalar_support_radius_over_core"] ** 2 * base_bound ** 5)
    lip = (eta0 + added_potential) / (1 - cap) ** 2 + 5 * (1 + cap) ** 4 * potential_piece
    assert added_potential + cap * lip < cap and lip < .5
    deviation = added_potential / (1 - lip)
    assert deviation < 2.0e-15
    # Registration of weak apparatus support and original sampling worldtubes.
    spacing = math.log(3) / 2
    sample_radii = [5 + side * spacing + shift * counters["halfspan"]
                    for side in [-1, 1] for shift in [-1, 1]]
    distance_areal = min(abs(x-y) for x in spec["weak_site_radii"] for y in sample_radii) * core
    distance_areal -= (spec["weak_site_tube_halfwidth_m"]
                       + core * (counters["sampling_cell_halfwidth"] + counters["shell_center_position_error_over_Rc"]))
    # dr/d(r_iso) = psi0^2 sqrt(A) <= upper(psi0)^2.
    distance_flat = distance_areal / base_bound ** 2
    direct_shell_potential = .5 * gc * total_mass / distance_flat
    assert direct_shell_potential < added_potential
    local_delta = direct_shell_potential + lip * deviation
    shell_volume = relative_power_change(local_delta, 6)
    # Reference ratio V/(V+Vref) changes by at most 1/4 times the log-volume ratio.
    # Both matched proper-volume standards and heads may move within the global bound.
    both_volumes_probability = 1.5 * math.log1p(2 * deviation / (1 - deviation))
    assert both_volumes_probability < counters["calibration_error_p"] / 100
    min_charge = beta * target_energy
    scalar_ceiling = 18 * wall["scalar_radial_vev_GeV"] ** 2 * (wall["wall_inverse_length_eV"] * 1e-9) ** 2
    kg_to_GeV4 = beam["kg_GeV"] * (beam["hbar_c_eVm"] * 1e-9) ** 3
    return {"iron_detector_count": number, "lab_gamma": gamma, "lab_mass_density_kg_equiv_m3": iron_lab,
            "local_momentum_density_c_units_kg_equiv_m3": beta * iron_lab,
            "iron_energy_GeV_already_in_2854": target_energy,
            "additional_DEC_energy_min_GeV": min_charge, "example_counterflow_energy_GeV": target_energy,
            "counterflow_part_of_old_extra_reserve": target_energy / beam["extra_nonbeam_reserve_GeV"],
            "per_stream_local_4piG_density_Rc_squared": 4 * math.pi * gc * core ** 2 * iron_lab,
            "iron_over_scalar_potential_ceiling": iron_lab * kg_to_GeV4 / scalar_ceiling,
            "base_conformal_factor_upper": base_bound, "background_weight_upper": eta0,
            "potential_only_weight_upper": potential_piece, "new_source_ball_radius_m": equivalent_ball_m,
            "new_direct_newton_weight_upper": added_potential, "contraction_factor_upper": lip,
            "whole_slice_relative_conformal_change": deviation,
            "relative_fixed_endpoint_spatial_distance_change": relative_power_change(deviation, 2),
            "shell_separation_areal_m_lower": distance_areal,
            "direct_shell_newton_weight_upper": direct_shell_potential,
            "shell_relative_conformal_change_including_backreaction": local_delta,
            "marked_shell_volume_fraction_change": shell_volume,
            "event_probability_shift_fixed_marked_material_regions": both_volumes_probability,
            "relative_scalar_curvature_change_at_heads_upper": math.expm1(-6 * math.log1p(-local_delta)),
            "weak_741m_spatial_length_absolute_change_m": experiment["fixed_common_material_clock"]["wall_ray_m"]
                                                        * relative_power_change(deviation, 2)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run()
    if args.write:
        (HERE / "results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    if args.check or not args.write:
        old = read("results.json")
        assert old.keys() == data.keys()
        for key in data:
            assert math.isclose(old[key], data[key], rel_tol=2e-12, abs_tol=1e-45), key
    print("2858: pointwise ADM obstruction, compensated inventory and spatial bounds verified")
