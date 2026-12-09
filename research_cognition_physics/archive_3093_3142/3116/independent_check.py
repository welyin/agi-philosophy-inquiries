"""Recompute the independent PZT port and substrate checks for round 3116."""

import argparse
import json
import math
from pathlib import Path


def compute():
    # Xu, Chu and Trolier-McKinstry, J. Appl. Phys. 86 (1999), 588–594.
    bulk_direct, bulk_optical, bulk_pressure = 305.0, 302.0, 304.0
    film_optical, film_pressure = 84.0, 88.0
    s11, s12, s13 = 13.8, -4.07, -5.80  # 10^-12 m²/N, paper Table I.
    poisson, young_gpa = 0.172, 149.7
    d31_abs_range = (40.0, 50.0)  # Typical material range, pC/N.
    poisson_compliance = 1000 * poisson / young_gpa
    converse_mix = -2 * s13 / (s11 + s12)
    direct_mix = -2 * (s13 + poisson_compliance) / (s11 + s12)
    full_mismatch = [(converse_mix - direct_mix) * d for d in d31_abs_range]
    observed_mismatch = film_pressure - film_optical
    design_pressure_pa = 4.0e5
    design_area_m2 = math.pi * (1.6e-3 / 2) ** 2
    design_force_n = design_pressure_pa * design_area_m2

    # Symmetric two-port compliance matrices in normalized positive units.
    compliance_cases = []
    for compliance in (1, 4):
        d, capacitance = 0.5, 2
        det = compliance * capacitance - d**2
        compliance_cases.append({
            "compliance": compliance, "capacitance": capacitance, "d": d,
            "determinant": det, "free_stroke_per_voltage": d,
            "shorted_charge_per_force": d, "external_block_force_per_voltage": -d / compliance,
            "open_circuit_compliance": det / capacitance,
        })
    assert all(item["determinant"] > 0 for item in compliance_cases)
    assert 0 < observed_mismatch < min(full_mismatch)
    assert abs(converse_mix - 1.19) < 0.01 and abs(direct_mix - 0.96) < 0.01

    def rounded(value):
        if isinstance(value, float):
            return round(value, 10)
        if isinstance(value, list):
            return [rounded(item) for item in value]
        if isinstance(value, dict):
            return {key: rounded(item) for key, item in value.items()}
        return value

    return rounded({
        "round": 3116,
        "paper_doi": "10.1063/1.370771",
        "bulk": {
            "direct_input_pC_per_N": bulk_direct, "free_stroke_prediction_pm_per_V": bulk_direct,
            "independent_optical_pm_per_V": bulk_optical,
            "absolute_residual_percent_of_input": 100 * abs(bulk_direct - bulk_optical) / bulk_direct,
            "corrected_pneumatic_pC_per_N": bulk_pressure,
        },
        "film": {
            "input_optical_pm_per_V": film_optical, "withheld_pneumatic_pC_per_N": film_pressure,
            "tabulated_s11_s12_s13_in_1e_minus12": [s11, s12, s13],
            "silicon_poisson_and_young_GPa": [poisson, young_gpa],
            "typical_abs_d31_range_pC_per_N": list(d31_abs_range),
            "converse_and_direct_transverse_mix_extremes": [converse_mix, direct_mix],
            "max_boundary_difference_range_pC_per_N": full_mismatch,
            "prediction_with_unknown_partial_restraint_pC_per_N": [film_optical, film_optical + max(full_mismatch)],
            "observed_difference_pC_per_N": observed_mismatch,
            "post_observation_fraction_of_extreme_range": [observed_mismatch / max(full_mismatch), observed_mismatch / min(full_mismatch)],
        },
        "candidate_step_not_an_extra_measurement": {
            "electrode_diameter_mm": 1.6, "differential_pressure_MPa": design_pressure_pa / 1e6,
            "compressive_force_magnitude_N": design_force_n,
            "charge_magnitude_forecast_pC": [design_force_n * film_optical, design_force_n * (film_optical + max(full_mismatch))],
            "charge_magnitude_using_measured_film_slope_pC": design_force_n * film_pressure,
        },
        "matching_ports_different_block_force_dimensionless": compliance_cases,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = compute()
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != data:
            raise SystemExit("3116 independent result mismatch")
        print("3116 independent check OK")
    else:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
