"""Reanalyse printed water/mercury data and bound a prospective *external* reading."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def curvature_envelope(radius, zmax, rmax):
    """Bounds on the even pair kernel's z curvature, units m^-4."""
    q = (rmax / (radius - zmax)) ** 2
    assert 0 <= q < 2 / 3 and 0 < zmax < radius
    lo = 6 * (1 - 1.5 * q) / (1 + q) ** 3.5 / radius ** 4
    hi = 3 * ((radius - zmax) ** -4 + (radius + zmax) ** -4)
    return lo, hi


def even_axial_field(radius, z, rho):
    def inward(s):
        return s / (s*s + rho*rho) ** 1.5
    return (inward(radius-z) + inward(radius+z)) / 2


def rounded(data):
    if isinstance(data, dict):
        return {key: rounded(v) for key, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [rounded(v) for v in data]
    return float(format(data, ".10g"))


def solve():
    water, hg, inv = [CFG[n] for n in ("water", "mercury", "inventory")]
    g_water = water["G_in_1e_minus_11"]
    reference = hg["G_conventional_in_1e_minus_11"]
    geom, u_geom_stat, u_geom_sys = hg["geometry_signal_ng"]
    observed, u_obs_stat, u_obs_sys = hg["measured_signal_ng"]
    predicted = geom * g_water / reference
    resid = observed - predicted
    std = [geom/reference * math.hypot(water["stat"], water["sys"]),
           g_water/reference * math.hypot(u_geom_stat, u_geom_sys),
           math.hypot(u_obs_stat, u_obs_sys)]
    std_ind = math.hypot(*std)
    cov_range = [max(0, 2*max(std) - sum(std)), sum(std)]
    up, u_up = hg["load_sweep_up_ug"]
    down, u_down = hg["load_sweep_down_ug"]
    heater, u_heater = hg["fixed_mass_heater_response_ng"]
    ru, rl, rd = hg["heater_temperature_ratio_upper_lower_difference"]
    m = inv["approx_m_kg"]
    r, outer, height = [a*1e-3 for a in inv["approx_r_R_h_mm"]]
    ur, u_outer, uh = [a*1e-6 for a in inv["u_r_R_h_um"]]
    axial_area_factor = outer**2-r**2
    u_frac = math.hypot(inv["u_mass_g_table_IV"]*1e-3/m,
                        2*r*ur/axial_area_factor, 2*outer*u_outer/axial_area_factor,
                        uh/height, inv["u_density_microgram_cm3"]*1e-6/inv["density_g_cm3"])
    pull = [math.sqrt(v) for v in inv["chi2_upper_lower"]]
    design = CFG["external_design"]
    radii = design["readout_radii_m"]
    zmax, rmax = design["maximum_abs_z_m"], design["maximum_cyl_radius_m"]
    travel = hg["travel_m"]
    assert 0 < travel < zmax
    (l1, u1), (l2, u2) = [curvature_envelope(R, zmax, rmax) for R in radii]
    ratio_envelope = [l2/u1, u2/l1]
    assert ratio_envelope[0] < 1/16 < ratio_envelope[1] < 1/8
    for j in range(17):
        z = (zmax-travel)*j/16
        for k in range(19):
            rho = rmax*k/18
            diffs = [even_axial_field(R,z+travel,rho) - even_axial_field(R,z,rho)
                     for R in radii]
            moment = z*travel + travel**2/2
            assert l1*moment <= diffs[0] <= u1*moment
            assert l2*moment <= diffs[1] <= u2*moment
            assert ratio_envelope[0] <= diffs[1]/diffs[0] <= ratio_envelope[1]
    # Area of the quadratic history about zero is irrelevant: the apparatus
    # sees the added force only at the intermediate source position.
    f_example = design["example_endpoint_invisible_force_ng"]
    def extra(s):
        return 4*f_example*s*(1-s)
    assert (extra(0),extra(.5),extra(1))==(0,f_example,0)
    return rounded({
        "water_to_Hg_ng":{
            "prediction":predicted,"actual":observed,"actual_minus_prediction":resid,
            "relative_residual_ppm":1e6*resid/predicted,
            "u_water_geometry_observation":std,"u_independent_blocks":std_ind,
            "conditional_signed_standardized_residual":resid/std_ind,
            "u_arbitrary_covariance_of_three_blocks":cov_range,
            "observed_force_N":observed*1e-12*hg["local_gravity_m_s2"]},
        "same_Cu_run_controls":{
            "load_increasing_minus_decreasing_ng":1000*(up-down),
            "u_ng_if_uncorrelated":1000*math.hypot(u_up,u_down),
            "sorption_ng_from_temperature_difference":heater/rd,
            "heater_stat_only_scaled_ng":u_heater/rd,
            "sorption_fraction_ppm_of_observed":1e6*(heater/rd)/observed,
            "single_temperature_channel_predictions_ng":[heater/ru,heater/rl],
            "intermediate_contrast_extra_force_ng":extra(.5)},
        "independent_inventory_closure":{
            "one_sigma_fraction_approx":u_frac, "one_sigma_kg_per_tank_approx":m*u_frac,
            "absolute_residuals_in_standard_units":pull,
            "absolute_mass_equivalent_kg_linearized_approx":[v*m*u_frac for v in pull]},
        "prospective_external_inward_mean":{
            "kernel_bounds_m_minus4":[[l1,u1],[l2,u2]],"far_over_near_interval":ratio_envelope,
            "minimum_acceleration_m_s2_approx_for_nominal_mass_and_G":[
                g_water*1e-11 * 2*m * travel**2/2 * v for v in (l1,l2)],
            "ratio_for_added_central_point_mass":(radii[0]/radii[1])**2}
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    raw = json.dumps(solve(), ensure_ascii=False, indent=2) + "\n"
    target = HERE/"results.json"
    if parser.parse_args().check:
        if raw != target.read_text(encoding="utf-8"):
            raise SystemExit("2237 result mismatch")
    else:
        target.write_bytes(raw.encode("utf-8"))
    print("2237 verified", hashlib.sha256(raw.encode()).hexdigest()[:12])
