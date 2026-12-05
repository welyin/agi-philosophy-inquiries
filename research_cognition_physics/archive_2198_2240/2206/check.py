"""Use only printed windows and positive spectral weights. No fit of a halo wavefunction."""
import argparse
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def calculate(cfg, window, first_moment, bound, radius):
    z = cfg["Z_core"]
    factor = 4*math.pi/(3*z*z)
    cutoff = cfg["continuum_cutoff_excitation_MeV"]
    threshold = cfg["one_neutron_threshold_MeV_rounded"]
    e_bound = cfg["bound_transition_MeV"]
    sum_rule = cfg["local_cluster_sum_MeV_e2_fm2"]
    left = sum_rule-first_moment-e_bound*bound
    missing = radius/factor-window-bound  # favorable point-neutron approximation
    assert threshold*window <= first_moment <= cutoff*window and left > 0
    lower_radius = factor*(window+bound)
    high_tail = left/cutoff
    upper_radius = lower_radius+factor*high_tail
    min_missed_low = max(0., (cutoff*missing-left)/(cutoff-threshold))
    min_added_sum = max(0., cutoff*missing-left)
    # Sharp limiting measure for the missing-low repair in this dataset:
    # absent strength just at threshold and remaining strength at the cutoff.
    feasible = left >= threshold*missing
    if feasible:
        assert 0 <= min_missed_low <= missing
        assert math.isclose(threshold*min_missed_low+cutoff*(missing-min_missed_low),
                            left, abs_tol=1e-11)
    assert math.isclose(upper_radius, factor*(window+bound+left/cutoff), abs_tol=1e-12)
    return {"remaining_first_moment":left, "maximum_extra_strength_above_cut":high_tail,
            "recoil_radius_lower_fm2":lower_radius, "recoil_radius_upper_fm2":upper_radius,
            "minimum_extra_radius_at_fixed_sum_fm2": radius-upper_radius,
            "minimum_new_low_window_strength_if_only_missing_counts":min_missed_low if feasible else None,
            "minimum_new_energy_sum_if_only_high_strength":min_added_sum,
            "required_energy_sum_multiplier_if_only_high_strength":1+min_added_sum/sum_rule}


def rounded(row):
    return {k:round(v,9) if v is not None else None for k,v in row.items()}


def audit():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    fields=["integrated_continuum_e2_fm2","energy_weighted_continuum_MeV_e2_fm2",
            "bound_strength_semiclassical_e2_fm2","optical_delta_mean_square_charge_radius_fm2"]
    means=[cfg[key][0] for key in fields]
    nominal=calculate(cfg,*means)
    alt=means.copy()
    alt[2]=cfg["bound_strength_quantum_analysis_same_events_e2_fm2"][0]
    boxes=[[x-e,x+e] for x,e in (cfg[key] for key in fields)]
    corners=[calculate(cfg,*v) for v in itertools.product(*boxes)]
    gap=min(row["minimum_extra_radius_at_fixed_sum_fm2"] for row in corners)
    pol=(sum(cfg["polarization_correction_MHz"])/cfg["field_shift_magnitude_MHz_per_fm2"])
    # Allow the full printed optical polarization correction to be removed
    # in the adverse direction in addition to the entire input rectangle.
    assert gap > pol
    return {"central_point_neutron_envelope":rounded(nominal),
            "same_bound_line_other_analysis_upper_fm2":round(calculate(cfg,*alt)["recoil_radius_upper_fm2"],9),
            "one_printed_width_rectangle": {
                "max_recoil_upper_fm2":round(max(row["recoil_radius_upper_fm2"] for row in corners),9),
                "min_radius_residual_fm2":round(gap,9),
                "missing_low_only_infeasible_corners":sum(
                    row["minimum_new_low_window_strength_if_only_missing_counts"] is None for row in corners),
                "min_missing_low_strength_in_feasible_corners":round(min(
                    row["minimum_new_low_window_strength_if_only_missing_counts"] for row in corners
                    if row["minimum_new_low_window_strength_if_only_missing_counts"] is not None),9),
                "whole_polarization_shift_plus_one_width_fm2":round(pol,9),
                "residual_after_additional_adverse_polarization_removal_fm2":round(gap-pol,9)}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    output=audit()
    if parser.parse_args().check:
        assert output==json.loads((HERE/"results.json").read_bytes())
        print("2206 verified halo finite-window moment and charge-radius envelopes, tail alternatives and shared optical input")
    else:
        print(json.dumps(output,indent=2))
