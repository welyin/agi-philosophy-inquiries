"""Compute the common principal speed, port reaction and wall-loss transfer."""
import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def transverse_force_window(reflected, transmitted, mirror_floor, cone):
    # Positive means force opposite the 90-degree reflected ray.
    # Uncollected power can leave in either lateral direction.
    q_r = reflected * mirror_floor
    q_t = transmitted
    te_lower = q_r * math.cos(cone) - (1 - q_r)
    tem_bound = q_t * math.sin(cone) + 1 - q_t
    return [te_lower - tem_bound, 1 + tem_bound]


def calculate(data):
    c, h = data["c_m_s"], data["h_J_s"]
    old, array, design = (data[k] for k in ("experiment_2009", "experiment_2017", "design"))
    gap = old["gap_mm"] * 1e-3
    short, long = (x * 1e-3 for x in old["lengths_mm"])
    fc = c / (2 * gap)
    impedance = design["vacuum_impedance_ohm"]
    resistance = design["skin_resistance_ohm"]
    reference_power = 1e-3 * design["wall_test_input_mW"]
    guides = []
    for f in old["design_frequencies_THz"]:
        r = fc / (f * 1e12)
        velocity_fraction = math.sqrt(1 - r * r)
        guides.append({
            "f_THz": f,
            "group_speed_over_TEM": velocity_fraction,
            "two_length_excess_group_delay_ps": (long-short)/c*(1/velocity_fraction-1)*1e12,
            "TE_to_TEM_power_attenuation": 2*r*r/velocity_fraction,
        })
    r = fc / (design["wall_test_freq_THz"]*1e12)
    v = c * math.sqrt(1-r*r)
    loss = 4*resistance/(impedance*gap) * r*r/(v/c)
    absorbed = reference_power*(-math.expm1(-loss*long))
    force = (absorbed/loss) * r*r/(gap*v)
    force_per_heat = impedance/(4*c*resistance)
    assert math.isclose(force/absorbed, force_per_heat, rel_tol=1e-14)
    r_cross = math.sqrt((math.sqrt(17)-1)/8)
    assert math.isclose(2*r_cross**2/math.sqrt(1-r_cross**2), 1.)
    pitch_gap = (array["mean_pitch_um"]-array["plate_thickness_um"])*1e-6
    theta = math.radians(array["incidence_deg"])
    normal = array["reported_cutoff_normal_THz_approx"]
    oblique = array["reported_cutoff_oblique_THz_approx"]
    pressure = []
    for row in array["measured_ports"]:
        reflected, transmitted = row["TE_reflected_vs_mirror"], row["TEM_transmitted_vs_open"]
        ideal = transverse_force_window(reflected, transmitted, 1., 0.)
        budget = transverse_force_window(reflected, transmitted, design["example_mirror_absolute_floor"],
                                        math.radians(design["example_collection_cone_half_angle_deg"]))
        assert budget[0] < ideal[0] <= ideal[1] < budget[1]
        pressure.append({"f_THz": row["f_THz"], "central_ray_certified_mirror_c_deltaF_over_P": ideal,
                         "illustrative_finite_collection_c_deltaF_over_P": budget})
    return {
        "aluminum_2009": {"geometry_cutoff_THz": fc/1e12, "short_guide_vacuum_round_trip_ps": 2*short/c*1e12,
                          "in_plane_rest_mass_kg": h*fc/c**2, "group_delay_and_loss_ratios": guides,
                          "loss_crossing_THz": fc/r_cross/1e12,
                          "designed_TE_wall_absorbed_uW": absorbed*1e6,
                          "designed_one_plate_force_pN": force*1e12,
                          "one_plate_force_per_absorbed_watt_N_per_W": force_per_heat},
        "steel_array_2017": {"geometry_normal_THz": c/(2*pitch_gap)/1e12,
                             "geometry_oblique_THz": c/(2*pitch_gap*math.cos(theta))/1e12,
                             "measured_normal_predicts_oblique_THz": normal/math.cos(theta),
                             "two_approx_edges_estimate_parallel_speed_over_external_c":
                                 math.sqrt(1-(normal/oblique)**2)/math.sin(theta),
                             "available_ports_predict_unmeasured_transverse_force_difference": pressure},
        "anisotropic_counterexample": {"TE_asymptotic_speed_over_air": 1.,
                                       "TEM_speed_over_air": design["anisotropic_normal_relative_epsilon"]**-0.5}
    }


def rounded(obj):
    if isinstance(obj, dict):
        return {key: rounded(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [rounded(value) for value in obj]
    return float(format(obj, ".10g")) if isinstance(obj, float) else obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(calculate(json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))))
    target = ROOT/"results.json"
    if args.check:
        assert result == json.loads(target.read_text(encoding="utf-8"))
        print("3113 branch speeds, two port budgets and wall-force transfer verified")
    else:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
