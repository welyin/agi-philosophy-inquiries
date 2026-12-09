"""3734. Independent tritium calibrations and laboratory capture holdouts."""

import argparse
import json
from math import hypot, isclose
from pathlib import Path


def calculate():
    # See the named primary sources and their table definitions in independent_review.md.
    measured_he, he_error = 1496.0, 4.0
    measured_d, d_error = 470.0, 29.0
    capture = []
    for cutoff, model, deuterium, helium, d_fit, he_fit in (
        (500, "IA", 381.7, 1355, 0, 0),
        (600, "IA", 380.8, 1351, 0, 0),
        (500, "FULL", 398.4, 1488, 0.9, 10),
        (600, "FULL", 397.1, 1495, 1.0, 9),
    ):
        ratio = deuterium / helium
        # Extremal box, without treating correlated fits as independent Gaussians.
        lo = (measured_he - he_error) * (deuterium - d_fit) / (helium + he_fit)
        hi = (measured_he + he_error) * (deuterium + d_fit) / (helium - he_fit)
        residual = measured_d - ratio * measured_he
        capture.append({"cutoff_MeV": cutoff, "model": model,
                        "D_s-1": deuterium, "He_s-1": helium,
                        "D_over_He": ratio, "D_at_measured_He_s-1": ratio * measured_he,
                        "D_box_fit_and_He_measurement_only_s-1": [lo, hi],
                        "difference_z_using_only_both_experimental_errors":
                            residual / hypot(d_error, ratio * he_error)})
    gt_empirical = 0.9484
    independent_scattering_fit = []
    for cutoff, one_body, full in zip((400, 450, 500, 550), (.9387, .9333, .9286, .9250),
                                       (1.0341, 1.0119, .9963, .9837), strict=True):
        independent_scattering_fit.append({"cutoff_MeV": cutoff,
                        "GT_empirical": gt_empirical, "GT_one_body_same_wavefunction": one_body,
                        "GT_full": full, "relative_excess": full / gt_empirical - 1,
                        "fraction_of_calculated_exchange_correction_needed":
                            (gt_empirical - one_body) / (full - one_body)})

    # The nuisance z is the three-body contribution, expressed in equivalent fm^3
    # of the two-body coefficient in the tritium amplitude. Only l + z is observed.
    pairs = []
    for ell, z in [(4.2, 0), (5.2, -1)]:
        pairs.append({"ell_fm3": ell, "three_body_equivalent_fm3": z, "tritium_combination": ell + z,
                      "lambda_pp_at_NNLO": 2.61 + .0104 * ell,
                      "SNO_NC_response_at_fixed_flux": 1 + .013 * (ell - 4)})
    lambda_nlo = 2.72 + .0087 * 6.01
    measured_ratio = measured_d / measured_he
    result = {"observed_D_over_He": measured_ratio,
              "observed_D_over_He_propagated_experimental_error":
                  hypot(d_error, measured_ratio * he_error) / measured_he,
              "capture_by_cutoff_and_current": capture,
              "strong_observables_fit_held_out_tritium_GT": independent_scattering_fit,
              "NNLO_one_datum_flat_direction": pairs,
              "flat_direction_pp_rate_ratio_at_fixed_kinematics":
                  (pairs[1]["lambda_pp_at_NNLO"] / pairs[0]["lambda_pp_at_NNLO"]) ** 2,
              "NLO_Nguyen_Vanasse": {"threshold_amplitude": lambda_nlo,
                        "from_coefficient_error_only": .0087 * 2.08,
                        "from_nominal_12_percent_truncation": .12 * lambda_nlo},
              "NNLO_BCV_conditional_tritium_match": {"ell_fm3": 4.2, "error_fm3": 3.7,
                        "SNO_NC_multiplier": 1 + .013 * .2, "propagated_from_ell_only": .013 * 3.7}}
    assert isclose(pairs[0]["tritium_combination"], pairs[1]["tritium_combination"])
    assert min(x["relative_excess"] for x in independent_scattering_fit) > .037
    assert 2.77 < lambda_nlo < 2.78
    assert max(x["D_at_measured_He_s-1"] for x in capture if x["model"] == "FULL") < 401
    assert min(x["D_at_measured_He_s-1"] for x in capture if x["model"] == "IA") > 421
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    calculated = calculate()
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != calculated:
            raise SystemExit("3734 independent mismatch")
        print("3734 independent OK")
    else:
        path.write_text(json.dumps(calculated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
