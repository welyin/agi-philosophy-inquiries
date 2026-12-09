"""Slow-orbit calibration, finite light path and the inherited two-mass current kernel."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def solar_observables(cfg):
    axis, width = cfg["jodrell_bank_1962_AU_km"]
    factor = (cfg["historical_Gaussian_k"]/cfg["seconds_per_day"])**2
    gm = factor*axis**3
    gm_band = [factor*(axis + i*width)**3 for i in (-1, 1)]
    ref = cfg["solar_GM_DE440_km3_s2"]
    c = cfg["c_km_s"]
    radii = [axis*x for x in cfg["illustrative_heliocentric_endpoints_AU"]]
    samples = []
    for size in cfg["impact_solar_radii"]:
        b = size*cfg["solar_radius_nominal_km"]
        legs = [math.sqrt(r*r - b*b) for r in radii]
        line_integral = sum(math.asinh(z/b) for z in legs)
        # Split the ray at its closest point and integrate in rapidity z=b*sinh(u).
        nodes, weights = np.polynomial.legendre.leggauss(40)
        bending_integral = 0.
        for z in legs:
            u_max = math.asinh(z/b)
            u = (nodes + 1)*u_max/2
            bending_integral += float(weights @ (1/np.cosh(u)**2))*u_max/(2*b)
        exact_bend = sum(z/r for z, r in zip(legs, radii))/b
        assert math.isclose(bending_integral, exact_bend, rel_tol=1.e-12)
        delay = 2*gm*line_integral/c**3
        bend = gm*bending_integral/c**2*180/math.pi*3600
        samples.append({"b_over_Rsun": size, "local_U_over_c2": gm/(b*c*c),
                        "lapse_only_roundtrip_delay_us": delay*1.e6,
                        "gamma_one_roundtrip_delay_us": 2*delay*1.e6,
                        "lapse_only_ray_direction_change_arcsec": bend,
                        "gamma_one_ray_direction_change_arcsec": 2*bend})
    fits = []
    for key in ("cassini_nine_parameter_gamma_minus_one", "cassini_twelve_parameter_gamma_minus_one"):
        delta, error = cfg[key]
        fits.append({"fit": key, "optical_amplitude_over_gamma_one": 1 + delta/2,
                     "reported_amplitude_width": error/2,
                     "GM_multiplier_needed_by_lapse_only": 2 + delta})
    return {"orbital_GM_km3_s2": gm, "orbital_GM_width_interval": gm_band,
            "relative_to_DE440": gm/ref, "fractional_upper_width": gm_band[1]/gm - 1,
            "AU_multiplier_needed_to_double_GM": 2**(1/3),
            "fixed_endpoint_predictions": samples,
            "roundtrip_lapse_only_delay_difference_us": samples[0]["lapse_only_roundtrip_delay_us"] -
                                                         samples[1]["lapse_only_roundtrip_delay_us"],
            "published_fits_same_observations": fits}


def microscopic_observables(cfg):
    spec = importlib.util.spec_from_file_location("original_straight_links", HERE.parent/"../archive_3387_3421/3413"/"check.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    sample = json.loads((HERE/cfg["material_results"]).read_text(encoding="utf8"))[-1]["root"]
    theta = sample["angle"]
    masses = sample["masses"]
    c0 = math.sqrt(sample["squared_matter_speed"])
    r, j = -math.tan(theta), math.cos(theta)
    size = cfg["microscopic_mesh"]
    k = (np.arange(size) + .5)*math.pi/size - math.pi/2
    channels = original.response(r, j, masses, k)["channels_heavy_light"]

    def branch(q):
        return original.finite_wave(r, j, masses, k, channels, q)["response_kernel_zero"]

    result = []
    for q in cfg["microscopic_axial_q"]:
        omega = branch(q)
        results = []
        for h in cfg["dispersion_difference_steps"]:
            left, right = branch(q-h), branch(q+h)
            vg = (right-left)/(2*h)
            curvature = (right + left - 2*omega)/h**2
            results.append({"step": h, "group_velocity": vg, "phase_delay_normalized_to_soft": c0/vg,
                            "wavevector_bending_normalized_to_soft": omega/(q*vg),
                            "group_delay_normalized_to_soft": c0*(1/vg - omega*curvature/vg**3)})
        assert max(abs(results[0][key] - results[1][key]) for key in (
            "phase_delay_normalized_to_soft", "wavevector_bending_normalized_to_soft",
            "group_delay_normalized_to_soft")) < 1.e-4
        result.append({"q": q, "frequency": omega, "local_minimum_pair_threshold_bound": 2*min(masses),
                       "derivatives": results})
    return {"soft_limit_speed": c0, "finite_q_examples": result}


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            compare(x, y)
    elif isinstance(a, str):
        assert a == b
    else:
        assert math.isclose(a, b, rel_tol=2.e-6, abs_tol=2.e-9), (a, b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    result = {"solar": solar_observables(cfg), "lattice": microscopic_observables(cfg)}
    output = HERE/"results.json"
    if parser.parse_args().check:
        compare(result, json.loads(output.read_text(encoding="utf8")))
        print("3425 orbit scale, light-time template and finite lattice phase response verified")
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
