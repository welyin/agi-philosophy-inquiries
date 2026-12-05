"""Recheck printed pressure onsets and the finite-cycle calorimetry constraint."""

import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
BAR_CM3_KG_TO_J_G = 1e-4


def pressure_holdout(row, anchor, heat_cool_slopes):
    # Compression favours the low-spin phase, as does cooling.
    slopes = heat_cool_slopes[::-1]
    predicted = [p + (row[0] - anchor[0]) * 1000 / slope
                 for p, slope in zip(anchor[2:4], slopes)]
    residual = [obs - pred for obs, pred in zip(row[2:4], predicted)]
    offsets = [r * slope / 1000 for r, slope in zip(residual, slopes)]
    return {"set_K": row[0], "P_pred_comp_decomp_bar": predicted,
            "P_print_comp_decomp_bar": row[2:4], "observed_minus_predicted_bar": residual,
            "midpoint_residual_bar": sum(residual)/2,
            "equivalent_onset_temperature_offsets_K": offsets,
            "minimum_unexplained_offset_each_branch_after_common_K": abs(offsets[0]-offsets[1])/2}


def cycle(row, envelope, uncertainties):
    q = row[6] - row[7]
    coefficient = BAR_CM3_KG_TO_J_G * row[1]
    bound = coefficient * envelope
    return {"set_K": row[0], "q_out_net_peaks_J_g": q,
            "min_full_volume_range_if_peaks_close_cm3_kg": abs(q)/coefficient,
            "max_hydrostatic_loop_work_abs_J_g_at_envelope": bound,
            "central_min_abs_missing_energy_J_g": max(0, abs(q)-bound),
            "min_abs_missing_if_heat_in_boxes_J_g": max(0, abs(q)-sum(uncertainties)-bound),
            "qcomp_over_printed_scomp_K": 1000*row[6]/row[8]}


def common_drift_floor(row, anchor, slopes, slope_errors, anchor_errors):
    # The imposed temperature step cancels between the two inferred branch steps.
    boxes = []
    for p, p0, slope, ds, dp in zip(row[2:4], anchor[2:4], reversed(slopes),
                                     reversed(slope_errors), anchor_errors):
        endpoints = [(slope+sign_s*ds)*(p-p0+sign_p*(0.5+dp))/1000
                     for sign_s in (-1,1) for sign_p in (-1,1)]
        boxes.append((min(endpoints),max(endpoints)))
    return max(0, boxes[0][0]-boxes[1][1], boxes[1][0]-boxes[0][1])/2


def solve(data):
    rows = data["S5_rows"]
    assert len(rows) == 5 and all(len(row) == 10 for row in rows)
    ana = data["analysis"]
    anchor = rows[ana["onset_intercept_from_S5_row_index"]]
    hold = [rows[i] for i in ana["held_out_S5_row_indices"]]
    s7 = data["S7"]
    geom = data["geometry"]
    n2 = data["S8_N2_isobaric_slopes_heating_cooling_K_kbar"]
    he = [s7["slope_heating_K_kbar"], s7["slope_cooling_K_kbar"]]
    box = data["S5_last_row"]["reported_parentheses_absolute_for_columns_2_to_9"]
    envelope = ana["hypothetical_full_volume_envelope_cm3_kg"]
    loops = [cycle(row, envelope, box[4:6] if i == len(rows)-1 else
                   [ana["single_row_heat_print_half_unit_J_g"]]*2)
             for i, row in enumerate(rows)]
    volume = data["diffraction_volume"]
    # A^3 per unit cell to cm^3/kg using four formula units and g/mol.
    cell_factor = volume["N_A_mol"]*1e-21/(volume["formula_units_per_cell_S11"]*data["S11_formula_weight_g_mol"])
    v9 = [row[-1] for row in volume["S9_T_K_P_bar_phase_volume_A3"]]
    v11 = volume["S11_320_345_K_A3"]
    axis_slope = [he[0]*eps/geom["at_300_bar_relative_volume_jump"]
                  for eps in geom["at_300_bar_cell_changes_fraction_abc"]]
    # Rectangular work loop attains the bounded-variation result exactly.
    assert math.isclose(sum(v*dp for v, dp in [(650+envelope,80),(650,-80)])
                        * BAR_CM3_KG_TO_J_G, loops[-1]["max_hydrostatic_loop_work_abs_J_g_at_envelope"])
    assert math.isclose(loops[-1]["min_full_volume_range_if_peaks_close_cm3_kg"],125)
    assert math.isclose(loops[3]["min_full_volume_range_if_peaks_close_cm3_kg"],200)
    assert loops[3]["min_abs_missing_if_heat_in_boxes_J_g"] > 2.4499
    assert abs(loops[2]["qcomp_over_printed_scomp_K"]-rows[2][0]) > 10
    return {
        "isobaric_N2_to_pressure_onsets": [pressure_holdout(r,anchor,n2) for r in hold],
        "N2_minimum_branch_offset_K_in_separate_displayed_boxes": [
            common_drift_floor(r,anchor,n2,data["S8_N2_isobaric_slopes_parentheses"],box[:2])
            for r in hold],
        "isobaric_He_to_N2_onsets_sensitivity_check": [pressure_holdout(r,anchor,he) for r in hold],
        "S5_individual_then_ten_cycle_mean": loops,
        "minimum_volume_333p1_for_exact_1_to_80_cm3_kg": abs(anchor[6]-anchor[7])/(79*BAR_CM3_KG_TO_J_G),
        "diffraction": {"A3_to_cm3_kg":cell_factor,
                        "S11_raw_345_minus_320_cm3_kg":(v11[1]-v11[0])*cell_factor,
                        "S9_raw_336_HS140_minus_LS300_cm3_kg":(v9[0]-v9[1])*cell_factor,
                        "S9_raw_300bar_351_minus_315_cm3_kg":(v9[2]-v9[3])*cell_factor,
                        "S9_six_point_max_minus_min_cm3_kg":(max(v9)-min(v9))*cell_factor},
        "specific_entropy_J_kg_K_from_S7_S11":1000*s7["entropy_J_mol_K"]/data["S11_formula_weight_g_mol"],
        "prospective_single_domain": {"axes_a_b_c_K_kbar":axis_slope,
            "c_minus_a_linear_shift_at_example_load_K":(axis_slope[2]-axis_slope[0])*ana["example_dead_load_kbar"]}}


def round_floats(value):
    if isinstance(value, dict):
        return {k: round_floats(v) for k,v in value.items()}
    if isinstance(value, list):
        return [round_floats(v) for v in value]
    return round(value,10) if isinstance(value,float) else value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    result = round_floats(solve(data))
    encoded = json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    path = HERE/"results.json"
    if args.check:
        if path.read_text(encoding="utf-8") != encoded:
            raise SystemExit("results.json differs")
    else:
        path.write_text(encoded,encoding="utf-8",newline="\n")
    print("2269 main PASS "+hashlib.sha256(encoded.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
