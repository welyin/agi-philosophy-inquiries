"""Replay the published force holdout and the conditional thermal bound."""

import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def force_contrast(row):
    return 1000 * (Fraction(str(row["up_nN"])) - Fraction(str(row["down_nN"])))


def interpolation_residual(z, contrasts):
    fraction = Fraction(z[1] - z[0], z[2] - z[0])
    return (1 - fraction) * contrasts[0] + fraction * contrasts[2] - contrasts[1]


def integrated_bounds(width, first, last, slope):
    assert width > 0 and slope > 0 and abs(last - first) <= slope * width
    mid = Fraction(width * (first + last), 2)
    spread = Fraction((slope * width) ** 2 - (last - first) ** 2, 4 * slope)
    bounds = (mid - spread, mid + spread)
    # Integrate each piecewise linear extremizer at its exact knot.
    for sign, target in zip((-1, 1), bounds):
        knot = (Fraction(width) + Fraction(last - first, sign * slope)) / 2
        value = first + sign * slope * knot
        area = (first + value) * knot / 2 + (value + last) * (width - knot) / 2
        assert 0 <= knot <= width and area == target
    return bounds


def compute(inputs):
    rows = inputs["rows"]
    z = [row["z_pm"] for row in rows]
    contrast = [force_contrast(row) for row in rows]
    design = inputs["prospective"]
    err = design["single_force_error_pN"]
    pos = design["single_coordinate_error_pm"]
    slope = design["slope_limit_pN_per_pm"]
    residual = interpolation_residual(z, contrast)
    # Each of three contrasts may shift by 2*err in either direction.
    trials = []
    for dz in itertools.product((-pos, pos), repeat=3):
        actual_z = [a + b for a, b in zip(z, dz)]
        for shifts in itertools.product((-2 * err, 2 * err), repeat=3):
            actual_d = [a + b for a, b in zip(contrast, shifts)]
            trials.append(interpolation_residual(actual_z, actual_d))
    span = z[2] - z[0]
    predicted_margin = residual - 4 * err - 2 * pos * abs(contrast[2] - contrast[0]) / span
    assert min(trials) == predicted_margin and predicted_margin == 47
    slopes = [(contrast[i+1] - contrast[i]) / (z[i+1] - z[i]) for i in (0, 1)]
    assert contrast == [100, 0, -50] and residual == 70
    curvature = 2 * (slopes[1] - slopes[0]) / span
    assert design["odds_test_coordinate_error_pm"] == 0
    width = z[1] - z[0]
    lo, hi = integrated_bounds(width, contrast[0], contrast[1], slope)
    # Both extremizers are monotone in both endpoint measurements.
    clo = integrated_bounds(width, contrast[0] - 2*err, contrast[1] - 2*err, slope)[0]
    chi = integrated_bounds(width, contrast[0] + 2*err, contrast[1] + 2*err, slope)[1]
    assert (clo, chi) == (lo - 2 * err * width, hi + 2 * err * width)
    kbt = inputs["constants"]["kB_J_per_K"] * inputs["apparatus"]["temperature_K"]
    j_mev = inputs["constants"]["joule_per_meV"]
    force_cap = design["local_abs_contrast_bound_on_dwell_support_pN"]
    excursion = design["maximum_excursion_from_each_registered_dwell_pm"]
    excursion_budget = 2 * force_cap * excursion
    def values(bounds, factor):
        return [round(float(v) * factor, 9) for v in bounds]
    def odds_rates(ratio):
        forward, reverse = (1 + ratio) / 2, (1 + ratio) / (2 * ratio)
        assert math.isclose(2 * forward * reverse / (forward + reverse), 1)
        return [forward, reverse]
    return {
        "published_contrast_pN": list(map(int, contrast)),
        "middle_predicted_pN": float(residual + contrast[1]),
        "middle_prediction_minus_printed_pN": float(residual),
        "minimum_peak_abs_curvature_pN_per_pm2_exact_centres": float(curvature),
        "per_force_critical_error_at_exact_z_pN": float(residual / 4),
        "minimum_residual_with_design_errors_pN": float(min(trials)),
        "thermal_local_log_odds_derivative_per_pm_if_equilibrium": values(contrast, 1e-24 / kbt),
        "signed_spectroscopic_gap_slope_GHz_per_pm_if_eigenforces": values(contrast, -1e-33 / inputs["constants"]["planck_J_s"]),
        "nominal_area_pN_pm": values((lo, hi), 1),
        "nominal_work_meV": values((lo, hi), 1e-24 / j_mev),
        "expanded_area_pN_pm_at_exact_coordinates": values((clo, chi), 1),
        "expanded_work_meV_at_exact_coordinates": values((clo, chi), 1e-24 / j_mev),
        "expanded_log_odds_change": values((clo, chi), 1e-24 / kbt),
        "lower_odds_multiplier": round(math.exp(float(clo) * 1e-24 / kbt), 7),
        "excursion_threshold_for_positive_log_odds_change_pm": round(float(clo)/(2*force_cap), 9),
        "lower_odds_multiplier_with_design_excursion": round(math.exp((float(clo)-excursion_budget)*1e-24/kbt), 7),
        "same_unlabelled_jump_rate_per_s_example": {
            "ratio_1_forward_reverse_per_s": odds_rates(1),
            "ratio_9_forward_reverse_per_s": odds_rates(9)
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = compute(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    payload = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    path = HERE / "results.json"
    if args.check:
        if path.read_text(encoding="utf-8") != payload:
            raise SystemExit("results.json differs; see inputs and calculation")
    else:
        path.write_bytes(payload.encode("utf-8"))
    print("2228 PASS", hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12])
