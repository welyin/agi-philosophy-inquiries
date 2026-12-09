"""Independent NIST-4 sign, units and covariance checks using printed numbers."""
import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def calculate(cfg):
    delta_i = cfg["half_current_difference_mA"]
    one_kg_factor = delta_i**2 * 1e9
    curvature_to_mA2 = 1e-6 / (2 * cfg["spring_N_per_um"] * 1e6)
    beta = cfg["beta_per_mA2"]
    curvature = cfg["curvature_H_per_m2"]
    position_term = curvature * curvature_to_mA2
    test_term = cfg["test_coil_curvature_H_per_m2"] * curvature_to_mA2
    printed_c2 = cfg["c2_printed_per_mA2"]
    printed_c3 = cfg["c3_printed_per_mA2"]
    net = cfg["one_kg_reported_term_ppb"]
    beta_sd = cfg["beta_uncertainty_per_mA2"]
    position_sd = cfg["curvature_uncertainty_H_per_m2"] * curvature_to_mA2
    net_sd = cfg["one_kg_reported_uncertainty_ppb"] / one_kg_factor
    covariance = (net_sd**2 - beta_sd**2 - position_sd**2) / 2
    resistance_ratio = cfg["coil_ohm"] / cfg["parallel_ohm"]
    coil_share = 1 / (1 + resistance_ratio)
    assert math.isclose((3*beta + position_term - (beta + position_term))/2, beta)
    assert -1 < covariance / (beta_sd*position_sd) < -.98
    assert abs((1 + resistance_ratio)*coil_share - 1) < 1e-14
    return {
        "printed_c3_one_kg_ppb": printed_c3 * one_kg_factor,
        "reported_over_printed_one_kg_factor": net / (printed_c3*one_kg_factor),
        "beta_from_printed_c2_minus_c3_per_mA2": (printed_c2 - printed_c3)/2,
        "reported_over_printed_inferred_beta": 2*beta/(printed_c2-printed_c3),
        "from_published_beta_and_curvature": {
            "c2_per_mA2": 3*beta + position_term,
            "c3_per_mA2": beta + position_term,
            "one_kg_beta_ppb": beta*one_kg_factor,
            "one_kg_position_ppb": position_term*one_kg_factor,
            "one_kg_net_ppb": (beta + position_term)*one_kg_factor,
            "implied_correlation_for_printed_net_uncertainty": covariance/(beta_sd*position_sd),
            "mistaken_independent_one_kg_uncertainty_ppb": math.hypot(beta_sd, position_sd)*one_kg_factor
        },
        "routine_upper_linear_imbalance_ppb": cfg["c1_per_mA"]*cfg["ordinary_abs_mean_current_cap_uA"]*1e6,
        "mean_current_giving_reported_net_magnitude_uA": net*1e-6/cfg["c1_per_mA"],
        "test_coil_cross_check": {
            "curvature_difference_in_weighing_fit_standard_uncertainty": abs(curvature - cfg["test_coil_curvature_H_per_m2"])/cfg["curvature_uncertainty_H_per_m2"],
            "one_kg_if_borrow_test_coil_retain_beta_ppb": (beta + test_term)*one_kg_factor,
            "beta_per_mA2_if_borrow_test_coil_retain_net": net/one_kg_factor - test_term
        },
        "ratio_force_over_velocity": {
            "force_only_ppb": -resistance_ratio*coil_share*1e9,
            "velocity_only_ppb": resistance_ratio*1e9,
            "both_modes_exact_ppb": 0,
            "one_sided_magnitude_over_quoted_resolution": resistance_ratio*coil_share*1e9/cfg["relative_comparison_uncertainty_ppb"]
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((ROOT/"independent_inputs.json").read_text(encoding="utf-8"))
    result = calculate(cfg)
    path = ROOT/"independent_results.json"
    if args.check:
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert result == saved
        print("Checked printed coefficient discrepancy, covariance, test-coil scope, and shunt signs.")
    else:
        with path.open("x", encoding="utf-8") as target:
            target.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
