"""Cross-check the published oscillation and Ramsey fits against withheld responses."""
import argparse
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def gas_clock_slope(a1, delta, n_cm3, mb, mf, constants):
    a0 = constants["a0_m"]
    hbar = constants["h_Js"] / (2 * math.pi)
    kf = (6 * math.pi**2 * n_cm3 * 1e6) ** (1 / 3)
    delta_a_sq = (2 * a1 + delta) * delta * a0**2
    scattering_difference = kf * (mb + mf)**2 * delta_a_sq / (2 * math.pi * mb * mf)
    hz_cm3 = 2 * hbar * abs(scattering_difference) / (mb * constants["amu_kg"]) * 1e6
    return hz_cm3 * 1e14


def lindhard_static(x):
    # x = q / (2 kF); the task uses 0 < x < 1.
    return 0.5 + (1 - x**2) * math.atanh(x) / (2 * x)


def calculate(inputs):
    cs, rb = inputs["Cs_Li"], inputs["Rb_K"]
    k = inputs["constants"]
    mb, mf = cs["mB_u_approx"], cs["mF_u_approx"]
    mass_factor = mb * (mb + mf) / mf**2
    f_b, f_f = cs["clock_B_Hz"], cs["clock_F_Hz"]
    scale = mass_factor * cs["radius_protocol_aBF_a0"]**2 * f_b / f_f**2 / 1000
    slope, slope_error = cs["clock_slope_mHz_per_a0"]
    predicted, error = scale * slope, scale * slope_error
    observed, stat, syst = cs["held_radius_delta_a_a0_stat_sys"]

    mb, mf = rb["mB_u_approx"], rb["mF_u_approx"]
    a1, a_error = rb["a1_a0_and_width"]
    delta, dstat, dsys = rb["delta_a_a0_stat_sys_from_intercept"]
    density, n_error = rb["nF_cm3_and_width"]
    expected_clock = gas_clock_slope(a1, delta, density, mb, mf, k)
    # Rectangular sensitivity, no independence or covariance assumption.
    limits = [(a1-a_error, a1+a_error), (delta-dstat-dsys, delta+dstat+dsys),
              (density-n_error, density+n_error)]
    box = [gas_clock_slope(a, da, n, mb, mf, k)
           for a, da, n in itertools.product(*limits)]
    measured, _, _ = rb["held_slope_change_1e14Hz_cm3_stat_sys"]
    energy_ratio = k["h_Js"] * rb["unperturbed_clock_Hz"] / (mb * k["amu_kg"] * k["c_m_s"]**2)
    kf_m = (6 * math.pi**2 * density * 1e6)**(1 / 3)

    q1, q2 = inputs["finite_window"]["q_over_kF"]
    tolerance = inputs["finite_window"]["fractional_static_tolerance"]
    k1, k2 = [lindhard_static(q / 2) for q in (q1, q2)]
    r_max = tolerance / (1 - tolerance) * q1**2 / 12
    velocity = inputs["finite_window"]["trial_velocity_over_vF"]
    trial_susceptibility_over_normal = 12 / q1**2
    fast_static_fraction = 1 / (3 * velocity**2 * trial_susceptibility_over_normal)
    # Critical rate from the retarded inverse r + q²/12 - i*pi*omega/(2*vF*q).
    damp_ratio = (2 / math.pi) * q1**2 / 12
    assert predicted < 0 and 0 < error < 1
    assert min(box) < measured < max(box)
    assert abs(k1 - (1 - q1**2 / 12)) < 1e-6
    return {
        "Cs_Li": {
            "conditional_delta_a_a0_same_compressibility": predicted,
            "released_clock_slope_width_a0": error,
            "required_radius_over_dipole_compressibility_times_vertex_factor": observed / predicted,
            "difference_in_observation_only_quadrature_widths": abs(observed - predicted) / math.hypot(stat, syst),
            "one_width_rectangular_ratio_bounds": [(abs(observed)-stat-syst)/(abs(predicted)+error),
                                                   (abs(observed)+stat+syst)/(abs(predicted)-error)]
        },
        "Rb_K": {
            "calculated_slope_magnitude_1e14Hz_cm3": expected_clock,
            "one_width_rectangular_input_envelope": [min(box), max(box)],
            "calculated_ratio_with_bare_slope": 1 + expected_clock / rb["base_slope_1e14Hz_cm3"],
            "observed_over_calculated": measured / expected_clock,
            "relative_contact_contrast": delta / a1,
            "rest_energy_contrast": energy_ratio,
            "contact_over_rest_energy_contrast": delta / a1 / energy_ratio,
            "kF_inverse_um": kf_m / 1e6
        },
        "normal_ideal_bath": {
            "density_kernel_q1_over_q2": k1 / k2,
            "inverse_laplacian_q1_over_q2": (q2 / q1)**2,
            "design_wavelengths_um_using_RbK_density": [2 * math.pi * 1e6 / (kf_m * q) for q in (q1, q2)],
            "conditional_critical_dimensionless_r_upper": r_max,
            "conditional_critical_decay_rate_over_vFq_at_q1": damp_ratio,
            "conditional_critical_decay_rate_q2_over_q1": (q2/q1)**3
        },
        "density_sum_rule": {
            "trial_susceptibility_over_normal": trial_susceptibility_over_normal,
            "maximum_fast_static_fraction_at_critical_target": fast_static_fraction,
            "maximum_fast_static_fraction_allowing_registered_tolerance": fast_static_fraction / (1-tolerance),
            "static_weighted_rms_frequency_over_vFq": math.sqrt(1 / (3 * trial_susceptibility_over_normal))
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    results = calculate(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    destination = HERE / "results.json"
    if opts.check:
        saved = json.loads(destination.read_text(encoding="utf-8"))
        def close(a, b):
            if isinstance(a, dict):
                return a.keys() == b.keys() and all(close(v, b[t]) for t, v in a.items())
            if isinstance(a, list):
                return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
            return math.isclose(a, b, rel_tol=2e-12, abs_tol=1e-20)
        if not close(results, saved):
            raise SystemExit("Mismatch in saved result")
        print("3105: cross-readout calibration, vertex and finite-wave-number tests passed")
    else:
        destination.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
