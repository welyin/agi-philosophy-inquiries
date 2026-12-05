"""Check ion-frequency contrasts and the independent Ho/Dy calorimetric endpoint."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def evaluate(inputs):
    rows = inputs["trap_table_2"]
    ref = inputs["reference"]
    mass = ref["Dy163_u"] * ref["u_eV"]
    ion = [r["neutral_eV"] - r["binding_eV"] for r in rows]
    # The common positive ionization energy is tiny in the reference mass,
    # but is never dropped when decomposing the measured Ho-Dy mass difference.
    raw = [(mass - r["q"] * ref["electron_eV"]) * r["ratio_excess_ppt"] * 1e-12
           for r in rows]
    assert all(abs(d - proxy) < 0.13 for d, proxy in zip(ion, raw))
    # The displayed corrected Q and binding entries can each round by 0.05 eV.
    # 163 u bounds every relevant HCI mass. This is an envelope, not a joint CI.
    max_mass = 163 * ref["u_eV"]
    widths = [max_mass * r["ratio_sigma_ppt"] * 1e-12 for r in rows]
    step = [a - b for a, b in zip(ion, ion[1:])]
    steps_box = [2 * (widths[i] + widths[i + 1]) + 0.2 for i in range(2)]
    pred39 = rows[0]["binding_eV"] + step[0]
    central, dw = inputs["published_neutral_eV"]
    h = inputs["HOLMES"]
    residual = h["endpoint_eV"] - central
    # Covariance-free rectangular propagation of the quoted asymmetric widths.
    lower = residual - h["width_minus_eV"] - dw
    upper = residual + h["width_plus_eV"] + dw
    baseline = central - h["line_M1_eV"]
    n = inputs["bare_reverse"]["q"] - rows[-1]["q"]
    min_reference = ((ref["Dy163_u"] - 2 * ref["Dy163_uncertainty_u"]) * ref["u_eV"]
                     - rows[-1]["q"] * ref["electron_eV"])
    # Count a possible 0.5 ppt of display rounding as well as two printed widths.
    last = rows[-1]
    min_gap = min_reference * (last["ratio_excess_ppt"] - 2*last["ratio_sigma_ppt"] - 0.5) * 1e-12
    ramp_sum = n * (n + 1) / 2
    curvature = (ion[-1] - n * step[-1]) / ramp_sum
    conservative_curvature = (min_gap - n * (step[-1] + steps_box[-1])) / ramp_sum
    # Equally incremented slopes minimize their largest one-step increase.
    # An arbitrarily small positive daughter threshold gives a sharp infimum.
    extra_energy = 0.01
    almost_optimal = curvature + extra_energy / ramp_sum
    trial_end = ion[-1] - sum(step[-1] + i*almost_optimal for i in range(1,n+1))
    assert abs(trial_end + extra_energy) < 1e-10
    assert lower < upper < 0 and step[0] - steps_box[0] > 1000
    assert step[1] + steps_box[1] < 0 and min_gap/n > 67
    m1 = h["line_M1_eV"]
    # Explicit below-endpoint alternative with identical phase-space-weighted
    # spectrum. This tests nonidentification for unrestricted positive A(E).
    tail = {}
    for energy in [m1, 2500., 2750.]:
        ratio = ((central-energy) / (central+10-energy))**2
        assert abs(ratio*(central+10-energy)**2 - (central-energy)**2) < 1e-8
        tail[str(energy)] = ratio
    return {
        "ion_energy_from_printed_table_eV": ion,
        "raw_ratio_times_reference_omitting_positive_Dy_ionization_eV": raw,
        "Dy_minus_Ho_incremental_ionization_eV_at_39_40": step,
        "two_width_box_plus_tabulation_halfwidth_eV": steps_box,
        "q39_cumulative_binding_predicted_from_q38_and_both_raw_ion_gaps_eV": pred39,
        "q39_calculated_binding_holdout_eV": rows[1]["binding_eV"],
        "q40_to_66_minimum_over_possible_maximum_eV_central": ion[-1]/n,
        "q40_to_66_strict_lower_eV_with_two_width_ratio_and_rounding": min_gap/n,
        "max_step_increase_strict_lower_central_eV": curvature,
        "max_step_increase_strict_lower_two_width_box_eV": conservative_curvature,
        "q66_gap_constant_last_increment_competitor_eV": ion[-1] - n*step[-1],
        "sharpness_witness_q66_gap_eV": trial_end,
        "HOLMES_minus_trap_eV": residual,
        "cumulative_binding_plus_host_and_scale_from_HOLMES_and_ion_trap_eV": [h["endpoint_eV"]-d for d in ion],
        "one_quoted_width_rectangle_eV": [lower, upper],
        "common_endpoint_response_slope_if_entire_residual_attributed_to_linear_scale_above_M1": residual/baseline,
        "HOLMES_typical_calibration_variation_eV_not_a_hard_bound": central*h["modeled_residual_scale_fraction"],
        "ECHo_A2_minus_trap_eV": inputs["ECHo"]["A2_endpoint_eV"] - central,
        "alternative_atomic_response_ratio_for_Q_plus_10eV_negligible_mass": tail
    }


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return round(value, 8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = rounded(evaluate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    output = (json.dumps(result, indent=2) + "\n").encode()
    path = HERE/"results.json"
    if check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit("Results differ from the frozen calculation")
    else:
        path.write_bytes(output)
    print("1984 main", hashlib.sha256(output).hexdigest()[:12])
