"""Reproduce round 3893's same-balance historical scale checks."""

import argparse
import json
from math import isclose
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parent


def ppm_difference(later, earlier):
    return 1e6 * (later - earlier) / earlier


def compare_public_results(reference, later):
    """Bounds on the SD of a difference when both marginal SDs are known."""
    delta = later["value"] - reference["value"]
    lo = abs(reference["u"] - later["u"])
    hi = reference["u"] + later["u"]
    return {
        "later_minus_reference": round(delta, 8),
        "change_relative_to_reference_ppm": round(ppm_difference(later["value"], reference["value"]), 5),
        "sd_difference_unknown_correlation": [round(lo, 8), round(hi, 8)],
        "abs_delta_over_sd_range": [round(abs(delta) / hi, 5), round(abs(delta) / lo, 5)],
    }


def calculate(inputs):
    first = inputs["original_1995"]
    revised = inputs["same_1995_data_recalculated_1999"]
    repeat = inputs["new_1998_run_published_1999"]
    steel = inputs["steel_run_published_2003"]
    pooled = inputs["combined_published_2003"]
    correction = ppm_difference(revised["value"], first["value"])
    old_against_new = compare_public_results(first, pooled)
    revised_against_new = compare_public_results(revised, pooled)
    repeat_against_new = compare_public_results(repeat, pooled)

    assert correction > 1300
    assert old_against_new["abs_delta_over_sd_range"][0] > 9
    assert revised_against_new["abs_delta_over_sd_range"][1] <= 1.0
    assert repeat_against_new["abs_delta_over_sd_range"][1] < 0.8
    # Fixed measured numerator: a change of inferred G has the inverse
    # effect on the equivalent divisor K. This is not a fitted physical K.
    equivalent_kernel = first["value"] / revised["value"]
    assert isclose(revised["value"] * equivalent_kernel, first["value"])
    return {
        "round": inputs["round"],
        "same_records_1995_published_to_reduced_again_ppm": round(correction, 5),
        "equivalent_change_of_geometric_divisor_if_numerator_fixed_ppm": round(1e6 * (equivalent_kernel - 1), 5),
        "2003_combined_vs_superseded_1995": old_against_new,
        "2003_combined_vs_revised_1995": revised_against_new,
        "2003_combined_vs_1998": repeat_against_new,
        "2003_steel_vs_1998_steel": {
            "difference": round(steel["value"] - repeat["value"], 8),
            "difference_relative_to_1998_ppm": round(ppm_difference(steel["value"], repeat["value"]), 5),
            "full_difference_uncertainty": None,
            "reason": "2003 steel-only error is Type A; the per-row full budget and cross-covariance are not inputs."
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((DIRECTORY / "independent_inputs.json").read_text(encoding="utf-8"))
    calculated = calculate(data)
    destination = DIRECTORY / "independent_results.json"
    if args.check:
        if json.loads(destination.read_text(encoding="utf-8")) != calculated:
            raise SystemExit("independent_results.json differs from the recomputation")
        print("3893 MSL independent checks passed")
    else:
        destination.write_text(json.dumps(calculated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
