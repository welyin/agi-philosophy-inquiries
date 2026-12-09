"""Reproduce the numerical comparison using only published text and captions."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def split_line(base, squared_shift):
    """Stable frequency differences for eigenvalues base**2 +/- squared_shift."""
    above = math.sqrt(base**2 + squared_shift)
    below = math.sqrt(base**2 - squared_shift)
    return {
        "upper_minus_bare_Hz": squared_shift / (above + base),
        "lower_minus_bare_Hz": -squared_shift / (below + base),
        "peak_to_peak_Hz": 2 * squared_shift / (above + below),
        "linear_peak_to_peak_Hz": squared_shift / base,
        "square_frequency_difference_Hz2": 2 * squared_shift,
    }


def calculate(data):
    setup = data["Bushev"]["Fig1_approximate_setup"]
    typical = data["Bushev"]["typical_parameters_from_text_following_Fig1"]
    observations = data["Bushev"]["observations_from_text"]
    old = data["Wilson_prior_optical_experiment"]
    const = data["calculation_conventions"]
    tau = 2 * math.pi
    mass = setup["mass_number"] * const["u_kg"]
    wavelength = typical["wavelength_nm"] * 1e-9
    wave_number = tau / wavelength
    gamma = tau * typical["Gamma_green_over_2pi_Hz"]
    hbar = const["h_J_s"] / tau
    pe, eps, base = typical["Pe"], typical["epsilon"], setup["mode_Hz"]
    axial_force = pe * eps * hbar * wave_number * gamma
    optical_curvature = 2 * wave_number * axial_force
    vacuum_Hz2 = optical_curvature / (mass * tau**2)
    projection = math.cos(math.radians(setup["mode_to_optical_axis_deg"])) ** 2
    pair = observations["successive_peak_to_peak_Hz"]
    measured_square_difference = 2 * base * pair
    curvature_half = mass * tau**2 * measured_square_difference / 2
    inferred = {}
    for name, factor in (("one_dimensional", 1.0), ("optical_axis_projection", projection)):
        product = pe * eps * measured_square_difference / (2 * vacuum_Hz2 * factor)
        inferred[name] = {
            "Pe_times_epsilon": product,
            "Pe_at_typical_epsilon": product / eps,
            "epsilon_at_typical_Pe": product / pe,
            "axial_peak_force_N": curvature_half / (2 * wave_number * factor),
        }
    timing = 2 * setup["mirror_distance_m"] / const["c_m_per_s"]
    lock_phase = 2 * wave_number * setup["lock_position_nm"] * 1e-9
    optical_test = {}
    for tag in ("epsilon_from_Fig3_fitted_curve", "typical_epsilon_from_text", "optimal_epsilon_from_text"):
        other = old[tag]
        optical_test[tag] = {
            "conditional_green_excited_level_amplitude_Hz": other * gamma / (2 * tau),
            "projected_peak_to_peak_Hz_if_Pe_and_geometry_transferred":
                split_line(base, vacuum_Hz2 * projection * other / eps)["peak_to_peak_Hz"],
        }
    return {
        "typical": {
            "mass_kg": mass,
            "recoil_frequency_Hz": const["h_J_s"] / (2 * mass * wavelength**2),
            "conditional_level_shift_amplitude_Hz": eps * gamma / (2 * tau),
            "force_peak_axial_N": axial_force,
            "acceleration_in_standard_gravity": axial_force / (mass * const["standard_gravity_m_per_s2"]),
            "axial_curvature_amplitude_N_per_m": optical_curvature,
            "bare_mode_stiffness_N_per_m": mass * (tau * base)**2,
            "axial_extra_frequency_Hz": math.sqrt(vacuum_Hz2),
            "mode_cosine_squared": projection,
            "published_1D_formula": split_line(base, vacuum_Hz2),
            "uniaxial_non_degenerate_mode": split_line(base, vacuum_Hz2 * projection),
        },
        "from_reported_pair_using_approximate_midfrequency": {
            "effective_mode_stiffness_difference_N_per_m": 2 * curvature_half,
            "effective_mode_stiffness_half_difference_N_per_m": curvature_half,
            "positive_slope_minus_negative_slope_squared_Hz2": measured_square_difference,
            "inversions_conditioned_on_model": inferred,
        },
        "unmeasured_rank_one_three_mode_trace": {
            "sum_of_three_paired_squared_frequency_differences_Hz2": 2 * vacuum_Hz2,
            "other_two_sum_if_typical_and_310_same_run_Hz2": 2 * vacuum_Hz2 - measured_square_difference,
            "other_two_sum_if_typical_and_54deg_Hz2": 2 * vacuum_Hz2 * (1 - projection),
            "lowest_mode_fraction_if_typical_and_310_same_run": measured_square_difference / (2 * vacuum_Hz2),
        },
        "optical_and_time_scales": {
            "mirror_switch_nm": wavelength * 1e9 / 4,
            "mirror_fringe_period_nm": wavelength * 1e9 / 2,
            "round_trip_s": timing,
            "round_trip_in_motional_periods": timing * base,
            "phase_at_nominal_10nm_rad": lock_phase,
            "minimum_fraction_if_10nm_hard_lock_bound": math.cos(lock_phase),
            "mean_fraction_if_10nm_gaussian_rms": math.exp(-lock_phase**2 / 2),
        },
        "older_separate_optical_preparations": optical_test,
    }


def check_tree(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            check_tree(a[key], b[key])
    else:
        assert math.isclose(a, b, rel_tol=2e-12, abs_tol=1e-30), (a, b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    result = calculate(data)
    typical = result["typical"]
    model = typical["published_1D_formula"]
    proj = typical["uniaxial_non_degenerate_mode"]
    assert 374 < model["peak_to_peak_Hz"] < 378
    assert 128 < proj["peak_to_peak_Hz"] < 132
    assert 0 < model["peak_to_peak_Hz"] - model["linear_peak_to_peak_Hz"] < 1e-4
    assert abs((model["upper_minus_bare_Hz"] - model["lower_minus_bare_Hz"]) / model["peak_to_peak_Hz"] - 1) < 2e-14
    trace = result["unmeasured_rank_one_three_mode_trace"]
    assert math.isclose(proj["square_frequency_difference_Hz2"] + trace["other_two_sum_if_typical_and_54deg_Hz2"],
                        trace["sum_of_three_paired_squared_frequency_differences_Hz2"], rel_tol=1e-14)
    square_difference = result["from_reported_pair_using_approximate_midfrequency"]["positive_slope_minus_negative_slope_squared_Hz2"]
    mid = data["Bushev"]["Fig1_approximate_setup"]["mode_Hz"]
    delta = data["Bushev"]["observations_from_text"]["successive_peak_to_peak_Hz"]
    assert (mid + delta / 2)**2 - (mid - delta / 2)**2 == square_difference
    target = HERE / "results.json"
    if args.check:
        check_tree(result, json.loads(target.read_text(encoding="utf-8")))
        print("3406 --check passed")
    else:
        target.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
