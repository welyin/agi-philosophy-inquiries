"""Sphere forward test and clock/force conversion; no plot digitisation."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def fields_at(radius, r):
    """Exact angular weight and its radial derivative in the exterior."""
    x = (radius / r) ** 2
    cosine = math.sqrt(1-x)
    return x/(2*(1+cosine)), -x/(2*r*cosine)


def run():
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    c, clk = data["constants"], data["clock"]
    design, ground, cyl = data["sphere_design"], data["ground"], data["cylinder"]
    radius = design["radius_m"]
    th, tb, tr = design["Th_K"], design["T0_K"], clk["reference_T_K"]
    em = design["nominal_emissivity"]
    d4 = (th/tr)**4-(tb/tr)**4
    d6 = (th/tr)**6-(tb/tr)**6
    dclk = d4+clk["eta"]*d6
    e300sq = 4*c["sigma_W_m2_K4"]*tr**4/(c["c_m_s"]*c["eps0_F_m"])
    ma, alpha = c["m_cs_kg"], ground["alpha_SI"]
    alpha_d = -2*c["h"]*c["nu_cs_Hz"]*clk["beta"]/e300sq
    a_pref = alpha/(2*ma)*e300sq*d4*em
    y_pref = clk["beta"]*dclk*em
    conversion = y_pref / a_pref
    # Leading correction to the ground-state sum over positive E1 oscillator
    # strengths: all Cs optical resonances have wavelength <= 894 nm.
    thermal_ratio = 1.380649e-23*tr*894e-9/(c["h"]*c["c_m_s"])
    leading_ground_bound = (40*math.pi**2/21)*thermal_ratio**2*d6/d4
    radiated = 4*math.pi*radius**2*em*c["sigma_W_m2_K4"]*(th**4-tb**4)
    measured = []
    for r in design["distances_m"]:
        weight, dw_dr = fields_at(radius, r)
        plus = fields_at(radius, r+r*1e-5)[0]
        minus = fields_at(radius, r-r*1e-5)[0]
        assert math.isclose((plus-minus)/(2e-5*r), dw_dr, rel_tol=7e-10)
        acceleration = a_pref*dw_dr
        a_newton = -c["G_m3_kg_s2"]*design["mass_kg"]/r**2
        y = y_pref*weight
        measured.append({"r_m":r,"angular_fraction":weight,"hot_minus_ambient_y":y,
            "clock_shift_microHz":y*c["nu_cs_Hz"]*1e6,
            "common_ac_shift_Hz":-alpha*e300sq*d4*em*weight/(2*c["h"]),
            "outward_radiative_acceleration_nm_s2":acceleration*1e9,
            "outward_newtonian_acceleration_nm_s2":a_newton*1e9,
            "thermal_over_newtonian_acceleration":acceleration/a_newton,
            "outward_excess_power_per_area_W_m2":radiated/(4*math.pi*r*r),
            "clock_gradient_per_m":y_pref*dw_dr,
            "a4_minus_a3_nm_s2":-c["h"]*c["nu_cs_Hz"]*y_pref*dw_dr/ma*1e9})
    r1, r2 = design["distances_m"][:2]
    nodes, weights = np.polynomial.legendre.leggauss(24)
    integ = (r2-r1)/2*sum(w*a_pref*fields_at(radius,(r1+r2+(r2-r1)*x)/2)[1]
                            for x,w in zip(nodes,weights))
    delta_y = measured[1]["hot_minus_ambient_y"]-measured[0]["hot_minus_ambient_y"]
    assert math.isclose(float(integ)*conversion, delta_y, rel_tol=1e-12)
    t0 = cyl["room_temperature_K"]

    def accel_temperature_ratio(exponent):
        return ((420/t0)**exponent-1)/((330/t0)**exponent-1)

    static_cross = c["G_m3_kg_s2"]*design["mass_kg"]*(1/r1-1/r2)/c["c_m_s"]**2
    dc = data["dc_clock_comparator"]
    dc_unit = e300sq/(1e10*c["nu_cs_Hz"])
    dc_beta = dc["k_Hz_per_kVcm_squared"]*dc_unit
    dc_beta_unc = dc["reported_conservative_unc"]*dc_unit
    def bath_weight(t):
        z = t/tr
        return z**4*(1+clk["eta"]*z**2)
    warm, *colds = clk["NIST_F1_F2_IT_K"]
    dc_y = [dc_beta*(bath_weight(warm)-bath_weight(t)) for t in colds]
    return {"round":3076,"field_300K_rms_V_m":math.sqrt(e300sq),
        "external_CPT_DC_to_fountain":{"dc_beta":dc_beta,"dc_beta_standard_unc":dc_beta_unc,
            "distance_to_fountain_beta_in_combined_sigma":abs(dc_beta-clk["beta"]) /
                math.hypot(dc_beta_unc, clk["beta_standard_unc"]),
            "predicted_warm_minus_cold_y":dc_y,"published_campaign_mean_y":
                clk["campaign_weighted_y"],"individual_campaign_weights_reconstructed":False},
        "delta_alpha_from_clock_SI":alpha_d, "delta_alpha_over_common_alpha":alpha_d/alpha,
        "clock_dynamic_multiplier_for_excess":dclk/d4,
        "leading_common_E1_relative_dynamic_term_upper_bound":leading_ground_bound,
        "angular_scalar_clock_gradient_per_ground_acceleration_s2_m2":conversion,
        "abs_gradient_to_universal_weak_gravity_ratio":abs(conversion)*c["c_m_s"]**2,
        "design_net_thermal_luminosity_W":radiated,"sphere_predictions":measured,
        "two_to_four_cm":{"clock_y_outer_minus_inner":delta_y,
            "clock_difference_microHz":delta_y*c["nu_cs_Hz"]*1e6,
            "integrated_radial_thermal_acceleration_m2_s2":round(float(integ),19),
            "static_mass_gravity_clock_y_outer_minus_inner":static_cross,
            "thermal_to_static_mass_gravity_clock_difference_ratio":delta_y/static_cross,
            "emissivity_only_fractional_unc_if_cylinder_value_transferred":
                design["emissivity_example_unc"]/em},
        "real_cylinder_public_summary":{"predicted_hot_excess_ratio_at_420_to_330_K":
            accel_temperature_ratio(4),
            "author_preprint_fit_exponent_distance_to_4_in_sigma":
            (cyl["authors_preprint_fitted_exponent"]-4)/cyl["authors_preprint_fitted_exponent_unc"],
            "ratio_from_author_fitted_exponent":accel_temperature_ratio(cyl["authors_preprint_fitted_exponent"]),
            "raw_accelerometer_traces_available_from_article":False,
            "clock_and_acceleration_measured_simultaneously":False}}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    checked=parser.parse_args().check
    result=run()
    path=HERE / "results.json"
    if checked:
        if result!=json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("Saved 3076 results differ")
        print("3076 finite-source clock and force transfer verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
