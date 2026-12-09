"""Recover the in-phase M2 clock component from gravimetry and VLBI."""
import argparse
import cmath
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def phasor(amplitude, degrees):
    return cmath.rect(amplitude, math.radians(degrees))


def site_mode(site):
    latitude, longitude = site
    return phasor(math.cos(math.radians(latitude)) ** 2, 2 * longitude)


def limits(values):
    return [min(values), max(values)]


def evaluate(data):
    g, v, clock = data["gravity"], data["displacement"], data["clock"]
    constants = data["constants"]
    radius = constants["earth_radius_m"]
    omega = 2 * math.pi / (3600 * constants["M2_period_h"])
    eta = omega**2 * radius / (2 * constants["standard_gravity_m_s2"])
    h = v["h2_real"]
    measured = phasor(g["observed_factor"], g["phase_deg"])
    rigid = g["rigid_reference_microGal"]
    check_load = abs(measured - g["table_solid_model_factor_for_normalization_check"]) * rigid
    assert abs(check_load - g["table_ocean_residual_microGal"]) < 0.001
    spatial_gain = abs(site_mode(clock["shanghai_sr_deg"]) - site_mode(clock["wuhan_yb_deg"])) / abs(site_mode(g["site_deg"]))
    unit_clock = 1e18 * rigid * 1e-8 * radius * spatial_gain / (2 * constants["c_m_s"]**2)
    ocean = phasor(clock["model_ocean_amp_e18"], clock["model_ocean_phase_vs_body_deg"])
    observed = math.hypot(clock["free_M2_cos_e18"], clock["free_M2_sin_e18"])
    error = observed / clock["empirical_M2_SNR"]
    series = {}
    for model, (amplitude, phase) in g["model_loads_amp_microGal_and_deg"].items():
        corrected = measured - phasor(amplitude / rigid, phase)
        k = (1 + (1 + eta) * h - corrected.real) / 1.5
        c_body = 1 + k - h
        body = unit_clock * c_body
        total = abs(body + ocean)
        quad = 2 * abs(corrected.imag) / 3 + abs((2 * eta - 1) / 3) * v["h2_imag_abs"]
        series[model] = {
            "body_gravity_real": corrected.real, "body_gravity_imag": corrected.imag,
            "k2_in_model": k, "clock_body_factor_real": c_body,
            "body_clock_e18": body, "combined_clock_e18": total,
            "absolute_residual_over_clock_se": abs(total - observed) / error,
            "omitted_body_quadrature_bound_e18_from_input_phasors": unit_clock * quad,
        }

    dk = data["counterexample"]["delta_k2"]
    dh = 1.5 * dk / (1 + eta)
    first = next(iter(series.values()))
    k0 = first["k2_in_model"]
    gravity = lambda h2, k2: 1 + (1 + eta) * h2 - 1.5 * k2
    assert math.isclose(gravity(h, k0), gravity(h + dh, k0 + dk), abs_tol=1e-14)
    body_change = dk - dh
    assert abs(body_change) > 0.01
    assert 0.24 < spatial_gain < 0.26 and 4 < observed < 5
    return {
        "round": 3056, "scope": "retrospective M2 amplitude at catalogue normalization",
        "moving_support_eta": eta, "rigid_normalization_load_check_microGal": check_load,
        "latitude_longitude_gain": spatial_gain, "unit_body_factor_clock_e18": unit_clock,
        "exposure_fraction": clock["exposure_h"] / (24 * clock["dates_span_days"]),
        "measured_joint_single_M2_norm_e18": observed, "measured_amp_se_from_SNR_e18": error,
        "body_e18_range": limits([x["body_clock_e18"] for x in series.values()]),
        "total_e18_range": limits([x["combined_clock_e18"] for x in series.values()]),
        "clock_se_residual_range": limits([x["absolute_residual_over_clock_se"] for x in series.values()]),
        "author_model_recombined_e18": abs(clock["author_model_body_amp_e18"] + ocean),
        "delta_clock_body_e18_per_VLBI_quoted_error": unit_clock * abs((2*eta-1)/3) * v["quoted_error"],
        "no_platform_minus_with_platform_e18": -unit_clock * 2 * eta * h / 3,
        "counterexample_delta_k": dk, "counterexample_delta_h": dh,
        "counterexample_delta_body_clock_e18": unit_clock * body_change,
        "ten_ocean_corrections_same_observation": series,
        "nonclaims": ["no clock fit to k or h", "no complete clock time series rerun",
                      "no independent ocean loading observation", "no source law from cognition"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    results = evaluate(data)
    path = HERE / "results.json"
    if options.check:
        if results != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("Stored results differ.")
        print("3056 OK")
    else:
        path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("3056 results written")


if __name__ == "__main__":
    main()
