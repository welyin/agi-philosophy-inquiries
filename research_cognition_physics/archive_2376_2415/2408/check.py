"""Simultaneous deformation calorimetry, reversed adherends, and a second calorimeter."""
import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
from math import sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "inputs.json").read_bytes())


def num(x):
    return round(float(x), 9)


def run():
    table = DATA["parallel_work_heat_table"]
    polymer, metal = table["polyimide_flexible"], table["aluminum_flexible"]
    wp, qp = F(polymer["work_in"]), F(polymer["heat_out"])
    wm, qm = F(metal["work_in"]), F(metal["heat_out"])
    up, um = wp-qp, wm-qm
    double = (qp/wp)/(qm/wm)
    zero_gain = (wm-wp)/(qm-qp)
    assert double == F(248,495) and zero_gain == F(7,22)
    # Sharpen independent multiplicative error threshold using the actual corners.
    threshold_common_U = (up-um)/(wp+qp+wm+qm)
    ranges = [val*sgn for val,sgn in zip((wp,qp,wm,qm),(1,-1,-1,1))]
    corner_diffs = [sum(r*(1+s*threshold_common_U) for r,s in zip(ranges,signs))
                    for signs in itertools.product((-1,1), repeat=4)]
    assert min(corner_diffs) == 0
    double_gate=(1-sqrt(double))/(1+sqrt(double))
    assert abs(double*((1+double_gate)/(1-double_gate))**2-1)<1e-12
    heat_cal = F(table["deformation_heat_precision_fraction"])
    role_storage = [(wp-wm)+gain*(qm-qp) for gain in (1-heat_cal,1+heat_cal)]
    area = F(table["illustrated_polyimide_event_area_cm2"])/10000
    area_row_mJ = [v*area*1000 for v in (wp,qp,up)]

    pet = DATA["pet_followed_into_solution_cell"]
    mw, mq, mg = (F(pet[key]) for key in ("work_in","heat_out","post_peel_excess_enthalpy"))
    precision = F(pet["solution_precision_J_g"])
    roles_residual = mw - mq - mg
    holdout = mq+mg
    sol_range = [mg-precision,mg+precision]
    other = [mw-mq*(1+heat_cal)-sol_range[1], mw-mq*(1-heat_cal)-sol_range[0]]
    pet_gains = [(mw-m)/mq for m in reversed(sol_range)]
    missing_common_residual = mw-zero_gain*mq-mg
    assert pet_gains[0] > zero_gain and roles_residual == F(1,5)
    return {
        "round":2408,
        "same_nominal_boundary_two_flexible_roles":{
            "retained_energy_J_m2":[num(up),num(um)],
            "heat_fraction":[num(qp/wp), num(qm/wm)],
            "area_and_common_gain_invariant_heat_fraction_double_ratio":str(double),
            "central_J_m2_extra_role_dependent_storage":num(up-um),
            "relative_heat_to_work_gain_to_erase_difference":str(zero_gain),
            "difference_J_m2_if_common_heat_gain_in_precision_window":list(map(num,role_storage)),
            "min_four_independent_relative_half_errors_to_hide_storage_difference":str(threshold_common_U),
            "min_four_independent_relative_half_errors_to_equalize_heat_work_fraction":num(double_gate),
            "polyimide_specific_run_mJ_work_heat_residual":list(map(num,area_row_mJ)),
            "illustrated_heat_over_minimum_detectable_heat":num(area_row_mJ[1]/F(table["integrated_heat_detection_limit_mJ"]))
        },
        "actual_PET_film_then_differential_solution_calorimetry":{
            "heat_plus_afterward_enthalpy_predicts_mechanically_observed_J_g":num(holdout),
            "measured_mechanical_J_g":num(mw),
            "residual_after_three_independent_channels_J_g":num(roles_residual),
            "post_peel_enthalpy_fraction_of_residual_central":num(mg/(mw-mq)),
            "other_contribution_interval_J_g_given_only_solution_precision_and_fixed_work_heat":[num(roles_residual-precision),num(roles_residual+precision)],
            "other_contribution_interval_J_g_given_heat_and_solution_halfwidths_and_exact_work":list(map(num,other)),
            "relative_heat_gain_range_if_work_solution_scales_fixed_and_other_contribution_zero":list(map(num,pet_gains)),
            "unexplained_J_g_if_shared_gain_for_equal_PI_Al_source":num(missing_common_residual),
            "required_solution_to_work_gain_if_same_PI_Al_source_and_PET_no_other_term":num((mw-zero_gain*mq)/mg)
        }
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    data=(json.dumps(run(),indent=2,allow_nan=False)+"\n").encode()
    target=HERE/"results.json"
    if cli.parse_args().check:
        if target.read_bytes()!=data:
            raise SystemExit("2408 frozen results mismatch")
    else:
        with target.open("xb") as file:
            file.write(data)
    print("2408",hashlib.sha256(data).hexdigest()[:12])
