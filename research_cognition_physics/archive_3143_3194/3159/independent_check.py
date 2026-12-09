"""Finite-window tests of a conformal static colour source and its heavy-probe extension."""

import argparse
import itertools
import json
import math
from pathlib import Path


def rounded(value):
    return round(value, 9)


def heldout_force(r01, r12):
    tension = 0.65 / (r01*r01 - 1)
    return 1 - tension + tension / (r12*r12)


def static_test():
    r01, dr01, r12, dr12 = 1.4968, 0.0069, 2.313, 0.069
    high, low = 1.65, 0.5
    response = heldout_force(r01, r12)
    corners = [heldout_force(a,b) for a,b in itertools.product(
        (r01-dr01,r01+dr01), (r12-dr12,r12+dr12))]
    constant = (high+low)/2
    return {
        "lattice_ratio_r0_r1": [r01,dr01],"lattice_ratio_r1_r2":[r12,dr12],
        "thresholds_r_squared_force":[high,1.0,low],
        "max_over_min_length":rounded(r01*r12),
        "optimal_constant_for_fractional_deviations_about_constant":rounded(constant),
        "required_relative_deviation_about_constant":rounded((high-low)/(high+low)),
        "calibrated_constant_at_r1_holdout_r2_relative_to_qcd":1.0,
        "cornell_sigma_r1_squared":rounded(0.65/(r01*r01-1)),
        "cornell_predicted_r2_squared_force":rounded(response),
        "cornell_prediction_with_input_range_only":[rounded(min(corners)),rounded(max(corners))],
        "cornell_center_relative_to_qcd":rounded(response/low - 1),
    }


def resonance_test():
    delta21 = 562.170
    delta31 = 893.813
    ratio = (1-1/9)/(1-1/4)
    predicted = ratio*delta21
    # Each measurement combines its statistical and systematic widths internally.
    # The inter-measurement covariance is unreported; use an outer width, no significance.
    sigma21 = math.hypot(0.007,0.088)
    sigma31 = math.hypot(0.015,0.107)
    return {"babar_2S_minus_1S_MeV":[delta21,0.007,0.088],
            "babar_3S_minus_1S_MeV":[delta31,0.015,0.107],
            "coulomb_prediction_3S_minus_1S_MeV":rounded(predicted),
            "observed_minus_prediction_MeV":rounded(delta31-predicted),
            "outer_measurement_width_of_difference_MeV":rounded(sigma31+ratio*sigma21),
            "observed_adjacent_gap_ratio":rounded((delta31-delta21)/delta21),
            "predicted_adjacent_gap_ratio":rounded(5/27)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    results = {"round":3159,"static_colour_source":static_test(),"heavy_probe_spectrum":resonance_test()}
    path = Path(__file__).with_name("independent_results.json")
    output = json.dumps(results,indent=2,ensure_ascii=False)+"\n"
    if args.check:
        if path.read_text(encoding="utf-8") != output:
            raise SystemExit("3159 independent result differs")
        print("3159 independent check passed")
    else:
        path.write_text(output,encoding="utf-8")


if __name__ == "__main__":
    main()
