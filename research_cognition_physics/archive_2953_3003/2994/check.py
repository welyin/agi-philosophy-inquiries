"""Fused silica (SiO2): inferred scattering power and measured mechanical ring-up."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def cross_section_rate(run, optics, constants):
    radius = run["radius_nm"] * 1e-9
    k = 2 * math.pi / (optics["lambda_nm"] * 1e-9)
    index = optics["refractive_index"]
    contrast = (index**2 - 1) / (index**2 + 2)
    cross_section = 8 * math.pi * k**4 * radius**6 * contrast**2 / 3
    intensity = run["power_mW"] * 1e-3 * k**2 * optics["numerical_aperture"]**2 / (2 * math.pi)
    scattered = cross_section * intensity
    mass = 4 * math.pi * radius**3 * optics["density_kg_per_m3"] / 3
    c = constants["c_m_per_s"]
    h = constants["h_J_s"]
    photon = h * c * k / (2 * math.pi)
    phonon = h * run["trap_kHz"] * 1e3
    impulse = h * k / (2 * math.pi)
    second_moment = 2 * impulse**2 / 5
    rate = (scattered / photon) * second_moment / (2 * mass * phonon)
    analytic = scattered * c * k / (5 * mass * c**2 * 2 * math.pi * run["trap_kHz"] * 1e3)
    assert math.isclose(rate, analytic, rel_tol=1e-13)
    return {"cross_section_m2": cross_section, "mass_kg": mass, "scattered_uW": scattered * 1e6,
            "events_per_s": scattered / photon, "per_event_y_impulse_second_moment_SI": second_moment,
            "power_into_y_W": rate * phonon, "rate_kphonons_s": rate / 1e3}


def transfer(lo, hi, constants, multiple):
    # G f is the energy added per time, in units of 10^6 h J/s.
    q = hi["power_mW"] / lo["power_mW"] * (hi["radius_nm"] / lo["radius_nm"])**3
    f1, f2 = lo["trap_kHz"], hi["trap_kHz"]
    g1, g2 = lo["observed_kphonons_s"], hi["observed_kphonons_s"]
    w1, w2 = lo["reported_width_kphonons_s"], hi["reported_width_kphonons_s"]
    factor = q * f1 / f2
    energy_ratio = g2 * f2 / (g1 * f1)
    effective_ratio = energy_ratio / q
    lowest = (g2 - multiple * w2) * f2 / ((g1 + multiple * w1) * f1) / q
    highest = (g2 + multiple * w2) * f2 / ((g1 - multiple * w1) * f1) / q
    h = constants["h_J_s"]
    return {"optical_energy_ratio": q, "transfer_factor_phonon": factor,
            "predicted_high_from_low_kphonons_s": g1 * factor,
            "held_out_minus_predicted_kphonons_s": g2 - g1 * factor,
            "predicted_low_width_only": factor * w1,
            "held_out_residual_interval_at_reported_width_multiple":
                [(g2 - multiple * w2) - factor * (g1 + multiple * w1),
                 (g2 + multiple * w2) - factor * (g1 - multiple * w1)],
            "measured_energy_ratio": energy_ratio, "necessary_transfer_gain_ratio": effective_ratio,
            "gain_ratio_width_box": [lowest, highest],
            "per_setting_symmetric_relative_gain_tolerance_to_fit":
                abs(effective_ratio - 1) / (effective_ratio + 1),
            "high_minus_predicted_W": 1e6 * h * f2 * (g2 - factor * g1)}


def compute():
    model = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    optics, si = model["silica"], model["SI"]
    rows = {row["id"]: row for row in model["observations"]}
    curves = {key: cross_section_rate(row, optics, si) for key, row in rows.items()}
    ref = cross_section_rate(model["reference"], optics, si)
    for key, curve in curves.items():
        assert abs(curve["rate_kphonons_s"] / rows[key]["paper_predicted_kphonons_s"] - 1) < .005
    low, high = rows["low"], rows["high"]
    pair = transfer(low, high, si, model["sensitivity_multiples"])
    q = pair["optical_energy_ratio"]
    p1, p2 = low["power_mW"], high["power_mW"]
    f1, f2 = low["trap_kHz"], high["trap_kHz"]
    y1 = low["observed_kphonons_s"] * f1
    y2 = high["observed_kphonons_s"] * f2
    intercept = (p2*y1 - p1*y2)/(p2 - p1)
    pair["required_constant_background_W"] = intercept * 1e6 * si["h_J_s"]
    pair["max_constant_background_W_in_two_width_box"] = (
        (p2 * (y1 + 2 * f1 * low["reported_width_kphonons_s"]) -
         p1 * (y2 - 2 * f2 * high["reported_width_kphonons_s"])) /
        (p2 - p1) * 1e6 * si["h_J_s"])
    pair["if_trap_frequency_alone_implies_intensity_high_kphonons_s"] = low["observed_kphonons_s"] * f2 / f1
    assert pair["max_constant_background_W_in_two_width_box"] < 0
    assert pair["gain_ratio_width_box"][0] > 1
    split = transfer(rows["small"], rows["large"], si, model["sensitivity_multiples"])
    extra = model["external_direction"]
    conditional = [x * extra["x_measured_K_s"] for x in extra["model_shape_x_y_z"]]
    w = model["sensitivity_multiples"]
    lower, upper = extra["yz_joint_measured_K_s"] - w * extra["yz_joint_width_K_s"], extra["yz_joint_measured_K_s"] + w * extra["yz_joint_width_K_s"]
    intervals = [[x * (extra["x_measured_K_s"]-w * extra["x_width_K_s"]),
                  x * (extra["x_measured_K_s"]+w * extra["x_width_K_s"])] for x in extra["model_shape_x_y_z"]]
    z = 2 * math.pi * model["test_separation_in_wavelengths"]
    # Marginal of the y-direction cosine t is 3(1+t^2)/8 on [-1,1].
    def even_moment(n):
        return .75 * (1 / (n+1) + 1 / (n+3))
    visibility = sum((-1)**j * z**(2*j) * even_moment(2*j) / math.factorial(2*j) for j in range(12))
    direct = 1.5 * (math.sin(z)/z + math.cos(z)/z**2 - math.sin(z)/z**3)
    assert math.isclose(direct, visibility, rel_tol=1e-13)
    estimate = 2 * (1-visibility) / z**2
    truncation_bound = z**2 * even_moment(4) / 12
    assert 0 <= even_moment(2) - estimate <= truncation_bound
    finite = {"separation_nm": optics["lambda_nm"] * model["test_separation_in_wavelengths"],
              "conditional_single_scatter_visibility": visibility,
              "inferred_second_moment_in_hbark_squared": estimate,
              "exact_second_moment": even_moment(2), "absolute_truncation_bound": truncation_bound}
    return {"material": optics["material"], "scattered_power_provenance": optics["scattered_power_provenance"],
            "reference": ref, "SI_nominal": curves, "fixed_sphere_power_holdout": pair,
            "finite_displacement_optical_check": finite,
            "different_sphere_size_holdout": split,
            "separate_SLD_apparatus": {"nominal_K_s_from_x": conditional,
                                       "from_x_width_box_K_s": intervals,
                                       "published_shared_yz_width_box_K_s": [lower, upper],
                                       "nominal_shape_overlap_at_two_widths": [lo <= upper and hi >= lower for lo, hi in intervals[1:]]}}


def compare(a, b):
    if isinstance(a, str):
        return a == b
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(compare(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(compare(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=2e-12, abs_tol=1e-95)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--write", action="store_true")
    choice.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = compute()
    path = HERE / "results.json"
    if args.write:
        path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    else:
        assert compare(results, json.loads(path.read_text(encoding="utf8")))
        print("2994: absolute recoil, same-sphere transfer, background bound and angular holdout verified.")
