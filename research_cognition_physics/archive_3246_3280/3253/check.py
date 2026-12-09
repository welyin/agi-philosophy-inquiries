"""PTB calibrations, independent clock ratios, and the dysprosium thermal ambiguity."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def multiply(factor, reading):
    return [factor * reading[0], abs(factor) * reading[1]]


def predict_sr(alpha, e3_cs, delta_k):
    moment, sigma = multiply(delta_k, alpha)
    return [e3_cs[0] + moment,
            abs(e3_cs[1] - sigma), e3_cs[1] + sigma]


def compare(prediction, holdout):
    mu, sigma_min, sigma_max = prediction
    diff = holdout[0] - mu
    return {"prediction_with_sigma_min_max": prediction, "holdout": holdout,
            "difference": diff,
            "signed_widths_sorted": sorted(
                diff / math.hypot(holdout[1], width)
                for width in [sigma_min, sigma_max])}


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    return float(f"{value:.12g}") if isinstance(value, float) else value


def run():
    raw = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    ptb, k = raw["ptb"], raw["electronic_K"]
    p = raw["solar_cosine_semirange_over_c2"]
    alpha_t = ptb["alpha_drift_1e_minus18_per_year"]
    alpha_cos = multiply(p * 1e18, ptb["alpha_solar_coefficient"])
    delta_k = k["Sr"] - k["Yb_E3"]
    sr_t = predict_sr(alpha_t, ptb["E3_Cs_drift"], delta_k)
    sr_cos = predict_sr(alpha_cos, ptb["E3_Cs_cosine"], delta_k)
    sr_y_u = [v * 1e-18 / p for v in sr_cos]
    observed_y_u = multiply(1e-18 / raw["sr"]["published_annual_u"],
                            raw["sr"]["published_annual_y"])
    ratio, error = multiply(k["Al"] - k["Hg"], alpha_t)
    dy = raw["dy"]
    odd = (dy["temperature_162_mHz_per_K"][0]
           - dy["temperature_164_mHz_per_K"][0]) / 2
    even = (dy["temperature_162_mHz_per_K"][0]
            + dy["temperature_164_mHz_per_K"][0]) / 2
    thermal_width = (dy["temperature_162_mHz_per_K"][1]
                     + dy["temperature_164_mHz_per_K"][1]) / 2
    odd_alpha = multiply(dy["response_Hz_per_fractional_alpha"] * 1e-15, alpha_cos)
    assert math.isclose(ratio, .57564) and math.isclose(sr_cos[0], -9.37996)
    assert abs(even) < thermal_width and math.isclose(odd, -31.5)
    return clean({
        "alpha_drift_1e_minus18_per_year": alpha_t, "alpha_cosine_1e_minus18": alpha_cos,
        "sr_drift_1e_minus18_per_year": compare(sr_t, raw["sr"]["ratio_drift"]),
        "sr_predicted_cosine_1e_minus18_with_sigma_span": sr_cos,
        "sr_annual_compare_original_normalization_y_over_u": compare(sr_y_u, observed_y_u),
        "sr_alternative_if_y_is_cosine_1e_minus18": compare(sr_cos, raw["sr"]["published_annual_y"]),
        "al_hg_drift_1e_minus18_per_year": compare([ratio, error, error], raw["al_hg"]["ratio_drift"]),
        "dy_matched_half_difference": {
            "alpha_annual_mHz": odd_alpha,
            "sample_odd_even_mHz_per_K": [odd, even],
            "even_slope_range_from_marginal_widths_mHz_per_K": [even - thermal_width, even + thermal_width],
            "same_signed_thermal_excursion_mK": 1e3 * odd_alpha[0] / odd,
            "thermometer_width_matching_Yb_alpha_width_mK": 1e3 * odd_alpha[1] / abs(odd),
            "possible_odd_shift_at_published_2K_stability_mHz": abs(odd)*dy["interaction_region_temperature_stability_K"],
            "even_channel_subtraction_factor_at_nominal_slopes": odd / even
        }
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = HERE / "results.json"
    result = run()
    if args.check:
        if json.loads(output.read_text(encoding="utf-8")) != result:
            raise SystemExit("3253 stored output differs")
        print("3253 main check passed")
    else:
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
