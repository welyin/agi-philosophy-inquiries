"""3046, offline lifetime/level-identity check on published measurements."""

import argparse
import json
import math
from pathlib import Path


FILE = Path(__file__).with_name("independent_results.json")
GAMMA = 1.302   # published CSRe Lorentz factor, treated as fixed in the box
RATE_G, WIDTH_G = .00371, .00012   # laboratory inverse microseconds
RATE_M, WIDTH_M = .00824, .00026


def loss_contrast_box(multiple):
    # Independent interval variation, without assuming a covariance matrix.
    low_half = (64-multiple)*(1+.334-.005*multiple)
    high_half = (64+multiple)*(1+.334+.005*multiple)
    low_delta = RATE_M-RATE_G-multiple*(WIDTH_M+WIDTH_G)
    high_delta = RATE_M-RATE_G+multiple*(WIDTH_M+WIDTH_G)
    return [low_delta-math.log(2)/(GAMMA*low_half),
            high_delta-math.log(2)/(GAMMA*high_half)]


def calculate():
    lines = [146, 311, 755, 1431]  # FATIMA caption rounded labels, in keV
    half_neutral, conversion = 64, .334
    half_bare = half_neutral*(1+conversion)
    pred_rate = math.log(2)/(GAMMA*half_bare)
    observed_rate = RATE_M-RATE_G
    half_six_upper = (63+4)*(1+.0238+.0004)*1e-3
    # Fractions computed without selecting decay times; lifetime only.
    log_p_six = -20*math.log10(2)/(GAMMA*half_six_upper)
    assert log_p_six < -60 and loss_contrast_box(3)[1] < 0
    return dict(
        gamma_label_sum_keV=sum(lines), reference_evaluation_keV=2644,
        individual_track_vs_ensemble=dict(excitation_to_optical_estimate_ps=11.9,
            two_peak_period_difference_ps=1000*(670.9383-670.92661),
            mass_gap_peak_keV=2626, mass_gap_width_keV=150),
        neutral_8plus_half_us=half_neutral, bricc_alpha=conversion,
        predicted_bare_rest_half_us=half_bare,
        predicted_half_box_us=[63*(1+.329), 65*(1+.339)],
        predicted_lab_intrinsic_rate_per_us=pred_rate,
        old_bare_rest_half_us=[102, 17], newer_published_bare_rest_half_us=[118, 7],
        derived_rest_half_using_rounded_rates_us=math.log(2)/(GAMMA*observed_rate),
        effective_alpha_using_published_central_half=118/64-1,
        alternative_old_neutral_71_us_prediction=71*(1+conversion),
        lab_state_dependent_loss_per_us=observed_rate-pred_rate,
        inferred_positive_isomer_loss_per_us=RATE_M-pred_rate,
        ratio_to_ground_loss=(RATE_M-pred_rate)/RATE_G,
        contrast_boxes_per_us={str(k): loss_contrast_box(k) for k in (1,2,3,4)},
        six_plus_rest_half_us_upper_one_box=half_six_upper,
        log10_survival_at_20us_of_original_six_plus_max=log_p_six)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--check", action="store_true")
    flags.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.write:
        FILE.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    else:
        assert result == json.loads(FILE.read_text(encoding="utf-8"))
        print("3046 independent checks passed")
