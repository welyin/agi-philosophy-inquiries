"""Finite geodesic volume exposure at the four tagged wall cells."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8-sig"))


def schwarzschild_release(z):
    """Volume Jacobian of a shell released from rest, z=t*sqrt(2m/r0^3)."""
    lo, hi = 0.0, math.pi
    for _ in range(60):
        eta = (lo + hi) / 2
        if eta + math.sin(eta) < 2 * z:
            lo = eta
        else:
            hi = eta
    eta = (lo + hi) / 2
    radial_ratio = (1 + math.cos(eta)) / 2
    radial_derivative = radial_ratio + 0.75 * math.sin(eta) * (eta + math.sin(eta)) / (1 + math.cos(eta))
    return radial_ratio**2 * radial_derivative


def average_volume_bounds(z, panels):
    # Raychaudhuri with Ricci=0 makes j nonincreasing. Add roundoff slack.
    samples = [schwarzschild_release(z * i / panels) for i in range(panels + 1)]
    return math.fsum(samples[1:]) / panels - 2e-14, math.fsum(samples[:-1]) / panels + 2e-14


def run():
    spec = read("inputs.json")
    old = read(spec["preparation"])
    walls = read(spec["walls"])
    scalar = read(spec["scalar"])
    apparatus = read(spec["apparatus"])
    c = read(spec["geometry_constants"])["speed_m_s"]
    radius = read(spec["wall_scale"])["wall_radius_m"]
    length = radius * walls["max_polar_exposure_over_Rc"]
    tidal = spec["normal_tidal_operator_cap_per_m2"]
    ricci = spec["abs_normal_ricci_cap_per_m2"]
    z = length * math.sqrt(tidal)
    assert 0 < z < math.pi / 2
    trace_budget = ricci * length**2 / 2
    # tan(y) <= y/cos(z) gives a stable upper bound, with no subtraction.
    distortion = z**4 / (4 * math.cos(z)**2)
    initial = old["event_probability_shift_fixed_marked_material_regions"]
    drift = initial + (2 * trace_budget + distortion) / 4
    guard = length / math.cos(z)
    delta = old["whole_slice_relative_conformal_change"]
    separation = old["shell_separation_areal_m_lower"] * (1 - delta)**2
    assert guard < spec["collar_initial_proper_m"] < separation
    assert drift < walls["calibration_error_p"]
    k = scalar["wall_inverse_length_eV"] * 1e-9
    w = scalar["scalar_radial_vev_GeV"]
    mp = scalar["planck_energy_GeV"]
    hc = apparatus["hbar_c_eVm"] * 1e-9
    assert math.isclose(radius, hc / k, rel_tol=1e-12)
    ricci_factor = 8 * math.pi / (mp * hc)**2
    potential_ceiling = 18 * w*w * k*k
    base_slope = 1 + 2 / (3 * math.sqrt(3)) * walls["extra_dimensionless_slope"]
    gradient_squared = (w * k * base_slope)**2 / (1 - delta)**4
    scalar_stress_cap = ricci / ricci_factor
    z_test = spec["trace_free_example_z"]
    jacobi_volume = schwarzschild_release(z_test)
    multiple = spec["trace_free_reference_radius_multiple"]
    reference_volume = schwarzschild_release(z_test / multiple**1.5)
    delta_p = abs(jacobi_volume - reference_volume) / (2 * (reference_volume + jacobi_volume))
    near_lo, near_hi = average_volume_bounds(z_test, 128)
    ref_lo, ref_hi = average_volume_bounds(z_test / multiple**1.5, 128)
    uniform_min = (ref_lo - near_hi) / (2 * (ref_lo + near_hi))
    uniform_max = (ref_hi - near_lo) / (2 * (ref_hi + near_lo))
    assert delta_p > 100 * walls["calibration_error_p"]
    assert uniform_min > 80 * walls["calibration_error_p"]
    return {
        "core_radius_m": radius,
        "proper_exposure_length_m": length,
        "proper_exposure_seconds": length / c,
        "tidal_z": z,
        "signed_weighted_ricci_absolute_bound": trace_budget,
        "quadratic_shape_loss_upper": distortion,
        "two_arm_finite_window_probability_shift_plus_initial": drift,
        "remaining_other_systematic_probability_allowance": walls["calibration_error_p"] - drift,
        "past_influence_radius_on_initial_slice_m_upper": guard,
        "tagged_shell_to_added_stream_initial_distance_m_lower": separation,
        "wall_scalar_initial_abs_Rnn_per_m2_upper": ricci_factor * potential_ceiling,
        "scalar_only_sufficient_Pi_squared_plus_abs_V_GeV4": scalar_stress_cap,
        "initial_spatial_scalar_gradient_squared_GeV4_upper": gradient_squared,
        "stress_cap_over_initial_spatial_gradient_squared_upper_bound": scalar_stress_cap / gradient_squared,
        "trace_free_test_schwarzschild_r0_m": length * math.sqrt(spec["trace_free_example_schwarzschild_compactness"]) / z_test,
        "trace_free_test_initial_tidal_operator_per_m2": (z_test / length)**2,
        "trace_free_test_volume_fraction": jacobi_volume,
        "trace_free_test_probability_shift_two_falling_arms": delta_p,
        "trace_free_test_uniform_exposure_shift_lower": uniform_min,
        "trace_free_test_uniform_exposure_shift_upper": uniform_max,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = run()
    if args.write:
        (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    else:
        saved = read("results.json")
        assert saved.keys() == out.keys()
        for key in out:
            assert math.isclose(saved[key], out[key], rel_tol=3e-13, abs_tol=0), key
        print("2859: finite exposure, causal collar, scalar calibration and trace-free control passed")
