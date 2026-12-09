"""Independent two-window intercept and a real mechanical cancellation benchmark."""

import argparse
from itertools import product
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def dispersion(weight, pole, omega):
    """Response increment after removal of the measured static stiffness."""
    return weight / (1 - (omega / pole) ** 2)


def residual_bounds(o1, o2, d1, d2, threshold, freq_half=0, response_half=0):
    lo1, hi1 = (o1 - freq_half)**2, (o1 + freq_half)**2
    lo2, hi2 = (o2 - freq_half)**2, (o2 + freq_half)**2
    assert 0 < lo1 <= hi1 < lo2 <= hi2 < threshold**2
    assert d2 - d1 > 2 * response_half
    r_max = hi1 / (lo2 - hi1)
    r_min = lo1 * (1 - hi2 / threshold**2) / (hi2 - lo1)
    low = d1 - response_half - r_max * (d2 - d1 + 2 * response_half)
    high = d1 + response_half - r_min * (d2 - d1 - 2 * response_half)
    return [low, high]


def real_air_track():
    # Yao, Zhou & Hu (2008), §§3–4. Read quoted text, not points on a plot.
    outer_g, inner_g, spring_N_m = 101.10, 46.47, 37.0
    inner_kg = inner_g / 1000
    pole_Hz = math.sqrt(2 * spring_N_m / inner_kg) / (2 * math.pi)
    zero_Hz = pole_Hz * math.sqrt(1 + inner_g / outer_g)
    motion_ratio = 2.03
    reported_Hz = 7.57
    ideal_motion_at_reported = 1 / (1 - (reported_Hz / pole_Hz)**2)
    return {
        "paper": "https://doi.org/10.1088/1367-2630/10/4/043020",
        "outer_and_inner_g": [outer_g, inner_g],
        "each_inner_spring_N_per_m": spring_N_m,
        "pole_Hz": pole_Hz,
        "predicted_cancellation_Hz": zero_Hz,
        "empirical_nearest_scan_Hz": reported_Hz,
        "reported_minus_predicted_Hz": reported_Hz - zero_Hz,
        "required_abs_inner_to_outer_ratio_for_zero": outer_g / inner_g,
        "reported_abs_ratio": motion_ratio,
        "model_signed_ratio_at_reported_frequency": ideal_motion_at_reported,
        "minimum_residual_mass_magnitude_from_central_ratio_g": abs(outer_g - inner_g * motion_ratio),
        "minimum_fraction_total_rest_mass_at_central_ratio": abs(outer_g - inner_g * motion_ratio) / (outer_g + inner_g),
    }


def compute():
    rigid_ring = json.loads((HERE.parent / "3025" / "inputs.json").read_text(encoding="utf-8"))
    cartridge = json.loads((HERE.parent / "3026" / "inputs.json").read_text(encoding="utf-8"))
    m = cartridge["dirac_mass"]
    p = 2 * math.pi / rigid_ring["ring_length"] * cartridge["dirac_velocity"]
    energy = math.hypot(m, p)
    w = (m * p / energy) ** 2
    original_pole = 2 * energy
    removed_mass = 2 * w / original_pole**3
    threshold, pole, extra = 6.0, 8.0, 0.055

    def differential(omega):
        removed = dispersion(removed_mass, original_pole, omega)
        added = dispersion(extra, pole, omega)
        return {"omega": omega, "original_blocked_minus_full": -removed,
                "with_hidden_locked_mass": added - removed, "new_residual": added}

    crossing = math.sqrt((extra - removed_mass) / (extra/original_pole**2 - removed_mass/pole**2))
    assert abs(differential(crossing)["with_hidden_locked_mass"]) < 1e-14
    assert differential(.8)["with_hidden_locked_mass"] > 0 > differential(1.5)["with_hidden_locked_mass"]
    o1, o2, o3 = .8, 1.5, 1.85
    d1, d2, d3 = (dispersion(extra, pole, o) for o in (o1, o2, o3))
    exact_bounds = residual_bounds(o1, o2, d1, d2, threshold)
    finite_bounds = residual_bounds(o1, o2, d1, d2, threshold, .0005, .00001)
    # Positive bare contact and positive second candidate residue; fits *both* windows.
    b1, b2 = (dispersion(1, threshold, o) for o in (o1, o2))
    alternative_mass = (d2 - d1) / (b2 - b1)
    alternative_contact = d1 - alternative_mass * b1
    assert min(alternative_contact, alternative_mass) > 0
    alternative_d3 = alternative_contact + dispersion(alternative_mass, threshold, o3)
    # Extrapolate the second candidate with independent finite calibration widths.
    # The ratio is monotone in each of the three ordered squared frequencies.
    fine_freq = 1e-5
    fine_readout = 1e-6
    predictions = []
    for a, b, c in product((-fine_freq, fine_freq), repeat=3):
        g1, g2, g3 = (dispersion(1, threshold, o) for o in (o1+a, o2+b, o3+c))
        extrapolation = (g3 - g1) / (g2 - g1)
        for e1, e2 in product((-fine_readout, fine_readout), repeat=2):
            predictions.append((1-extrapolation)*(d1+e1) + extrapolation*(d2+e2))
    target_high = dispersion(extra, pole, o3+fine_freq) + fine_readout
    high_band_test_gap = min(predictions) - target_high
    assert high_band_test_gap > 0
    assert abs(alternative_contact + alternative_mass * b2 - d2) < 1e-14
    assert all(exact_bounds[0] - 1e-14 <= val <= exact_bounds[1] + 1e-14
               for val in (extra, alternative_mass + alternative_contact))
    assert finite_bounds[0] < exact_bounds[0] < exact_bounds[1] < finite_bounds[1]
    return {
        "original": {"active_one_direction_weight": w, "pole": original_pole,
                     "zero_frequency_lost_inertia": removed_mass},
        "positive_hidden_tether": {"mass_in_s_coordinate": extra, "natural_frequency": pole,
                                  "locked_force_spectral_weight": extra * pole**3 / 2,
                                  "commutator_sum_rule_contribution": extra * pole**4},
        "branch_response": [differential(o) for o in (0, original_pole/5, o1, original_pole/2, o2, o3)],
        "sign_reversal_frequency": crossing,
        "two_window_residual": {
            "frequencies": [o1, o2, o3],
            "threshold": threshold,
            "first_two_readouts": [d1, d2],
            "intercept_bounds_exact_windows": exact_bounds,
            "intercept_bounds_frequency_half_0p0005_readout_half_0p00001": finite_bounds,
            "pure_contact_matched_at_first_window": d1,
            "separation_at_second_window_from_pure_contact": d2-d1,
            "alternative_pole": threshold, "alternative_mass": alternative_mass,
            "alternative_contact": alternative_contact, "alternative_total_at_rest": alternative_mass + alternative_contact,
            "original_and_alternative_at_third_window": [d3, alternative_d3],
            "separation_at_third_window_after_two_exact_fits": abs(d3 - alternative_d3),
            "third_window_competing_prediction_with_all_freq_half_1e_5_and_two_training_responses_half_1e_6":
                [min(predictions), max(predictions)],
            "third_window_gap_after_target_and_training_widths": high_band_test_gap,
            "max_tail_sumrule_allowing_at_most_original_lost_inertia": removed_mass * threshold**4,
        },
        "independent_real_air_track": real_air_track(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    results = compute()
    path = HERE / "independent_results.json"
    if args.write:
        path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    elif json.loads(path.read_text(encoding="utf-8")) != results:
        raise SystemExit("3030 independent numerical mismatch")
    print("3030 independent audit passed")


if __name__ == "__main__":
    main()
