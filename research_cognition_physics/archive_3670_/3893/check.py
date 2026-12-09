"""Hold out the steel-source response; no pooled G is used to train the model."""

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist


HERE = Path(__file__).resolve().parent


def fit(samples):
    precision = [1 / row["u_type_a"] ** 2 for row in samples]
    total = sum(precision)
    mean = sum(w * row["g"] for w, row in zip(precision, samples)) / total
    return mean, 1 / math.sqrt(total), [w / total for w in precision]


def fieller_ppm(copper, u_copper, steel, u_steel, z):
    # Write the normal acceptance inequality in x = steel/copper - 1.
    # This form preserves precision when the excess is only a few ppm.
    difference = steel - copper
    a = copper ** 2 - (z * u_copper) ** 2
    b = -2 * (difference * copper + (z * u_copper) ** 2)
    c = difference ** 2 - z ** 2 * (u_steel ** 2 + u_copper ** 2)
    if a <= 0:
        raise ValueError("The chosen confidence level does not bound the ratio.")
    root = math.sqrt(b * b - 4 * a * c)
    return [1e6 * (-b - root) / (2 * a), 1e6 * (-b + root) / (2 * a)]


def calculate(data):
    samples = data["training_source_copper"]
    steel_row = data["held_source_stainless_steel"]
    copper, u_copper, copper_weights = fit(samples)
    steel, u_steel = steel_row["g"], steel_row["u_type_a"]
    difference = steel - copper
    u_diff = math.hypot(u_steel, u_copper)
    level = data["ratio_working_coverage"]
    coverage_z = NormalDist().inv_cdf((1 + level) / 2)
    interval = fieller_ppm(copper, u_copper, steel, u_steel, coverage_z)
    ratio = steel / copper
    ratio_u = math.hypot(u_steel, ratio * u_copper) / copper
    # Independent check of both limits in the original, unexpanded equation.
    for value in interval:
        r = 1 + value / 1e6
        assert math.isclose(abs(steel - r * copper),
                            coverage_z * math.hypot(u_steel, r * u_copper),
                            rel_tol=1e-10)
    pooled, pooled_u, pooled_weights = fit(samples + [steel_row])
    steel_fraction = pooled_weights[-1]
    hidden = data["illustrative_hidden_material_contrast_ppm"]
    b_copper, b_steel = -steel_fraction * hidden, (1 - steel_fraction) * hidden
    weighted_bias = (1 - steel_fraction) * b_copper + steel_fraction * b_steel
    assert abs(weighted_bias) < 1e-12 and abs(b_steel - b_copper - hidden) < 1e-12
    assert abs(ratio - 1) < 1e-4 and interval[0] < 0 < interval[1]
    assert abs(pooled - data["combined_published"]["g"]) < 1e-5
    return {
        "unit": data["unit"],
        "copper_prediction": copper,
        "u_copper_type_a": u_copper,
        "copper_precision_weights": copper_weights,
        "copper_consistency_chi_square_df2": sum(
            ((item["g"] - copper) / item["u_type_a"]) ** 2 for item in samples),
        "held_steel": steel,
        "observed_minus_predicted": difference,
        "u_difference": u_diff,
        "standardized_residual": difference / u_diff,
        "effective_ratio_excess_ppm": (ratio - 1) * 1e6,
        "effective_ratio_first_order_standard_error_ppm": ratio_u * 1e6,
        "ratio_excess_fieller_95pct_type_a_only_ppm": interval,
        "all_four_reconstructed_mean_for_check_only": pooled,
        "all_four_reconstructed_u_type_a_for_check_only": pooled_u,
        "common_reported_type_a_b_quadrature_ppm": math.hypot(
            data["combined_published"]["relative_type_a_ppm"],
            data["combined_published"]["relative_type_b_ppm"]),
        "example_null_direction_of_linear_pooled_statistic": {
            "steel_fraction_in_reconstructed_statistic": steel_fraction,
            "additive_shifts_in_ppm_of_a_common_nominal_scale": [b_copper, b_steel],
            "pooled_shift_ppm": weighted_bias, "contrast_shift_ppm": hidden
        }
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    path = HERE / "results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(f"3893 copper prediction {result['copper_prediction']:.8f}, "
          f"steel residual {result['standardized_residual']:.4f} standard errors")


if __name__ == "__main__":
    main()
