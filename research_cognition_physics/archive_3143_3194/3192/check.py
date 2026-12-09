"""A zero-current rotation interval predicted independently of Tate's fitted mass."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def null_interval(h, mass, area):
    return h / (4 * math.pi * mass * area)


def run():
    t = DATA["Tate_1989_Table_I"]
    si = DATA["CODATA_2022"]
    area = t["cold_area_cm2"] * 1e-4
    round_area = math.pi * (t["cold_mean_diameter_cm"] / 2) ** 2
    assert abs(round_area - t["cold_area_cm2"]) < t["cold_area_uncertainty_cm2"]
    free = null_interval(t["h_J_s"], 2 * t["m_e_kg"], area)
    theory = free / t["theory_observable_ratio"]
    observed = free / t["measured_observable_mass_over_2me"]
    u = t["quoted_total_uncertainty"]
    # Equivalent units of the published ratio, not an additional frequency datum.
    theory_pull = ((t["measured_observable_mass_over_2me"] - t["theory_observable_ratio"])
                   / math.hypot(u, t["theory_observable_uncertainty"]))
    q = -2 * si["unit_charge_C"]
    pair = 2 * si["m_e_kg"]
    flux_quantum = si["h_J_s"] / abs(q)
    london = -2 * pair / q
    modern = null_interval(si["h_J_s"], pair, area)
    assert abs(london * (2 * math.pi * modern) * area / flux_quantum - 1) < 1e-13
    half_field = flux_quantum / (2 * area)
    shifted_hz = -q * half_field / (4 * math.pi * pair)
    assert abs(shifted_hz / modern - .5) < 1e-13
    assert abs(null_interval(si["h_J_s"], pair / 2, area) / modern - 2) < 1e-13
    b = DATA["Brickman_1969_table_I_B"]
    historical_london = 1.137e-7  # 1969 paper, Eq. (2), in G per rad/s
    bulk_inferred = [historical_london * (1 + s / 100) * 1e8
                     for s in b["mean_London_slope_offsets_percent"]]
    return {
        "round": 3192, "cold_area_from_mean_diameter_cm2": round(round_area, 9),
        "cold_area_relative_uncertainty_ppm": round(1e6 * t["cold_area_uncertainty_cm2"] / t["cold_area_cm2"], 5),
        "predictions_and_conversions_mHz": {
            "free_pair_1989_constants": round(1e3 * free, 9),
            "historical_Nb_observable_theory": round(1e3 * theory, 9),
            "equivalent_to_published_mass_estimator_not_raw_data": round(1e3 * observed, 9),
            "bare_free_pair_modern_constants": round(1e3 * modern, 9),
            "single_electron_alternative_modern": round(2e3 * modern, 9)},
        "simple_pair_frequency_minus_fit_equivalent_in_microHz": round(1e6 * (free - observed), 7),
        "historical_Nb_theory_frequency_minus_fit_equivalent_in_microHz": round(1e6 * (theory - observed), 7),
        "mass_ratio_discrepancy_in_total_uncertainties": round((t["measured_observable_mass_over_2me"] - 1) / u, 5),
        "mass_ratio_historical_theory_discrepancy_ppm": round(1e6 * (t["measured_observable_mass_over_2me"] - t["theory_observable_ratio"]), 4),
        "historical_theory_pull_using_theory_2ppm": round(theory_pull, 5),
        "flux_quantum_Wb": flux_quantum, "London_parallel_field_pT_per_rad_per_s": round(1e12 * london, 9),
        "London_equivalent_flux_quanta_per_Hz_of_rotation": round(1 / modern, 7),
        "London_field_at_5_Hz_pT": round(1e12 * london * 10 * math.pi, 6),
        "London_equivalent_flux_increments_at_5Hz": round(5 / modern, 6),
        "half_flux_applied_change_pT": round(half_field * 1e12, 9),
        "predicted_zero_current_intercept_shift_mHz": round(1e3 * shifted_hz, 9),
        "ordinary_charge_slope_residual_over_fit_se": round((t["fitted_normal_state_charge_slope"] - t["geometry_charge_slope"]) / t["fitted_slope_uncertainty"], 6),
        "independent_Sn_film_inferred_London_slope_pT_per_rad_per_s": bulk_inferred,
        "independent_Sn_film_common_calibration_percent": 100 * b["system_calibration_relative_uncertainty"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path = HERE / "results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
        print("3192 OK: cold area, flux quantum, rotation nulls, nuisance slope, independent tin film")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
