"""Translate the measured Yb ratio, in mV/cm, to a Cs SI amplitude ratio."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def charge(species, weak):
    return abs(weak["q_n"] * species["N"] + weak["q_p"] * species["Z"])


def compute(data):
    source, target = (data["material"][key] for key in ("source", "target"))
    y, e, h, aux = (data[key] for key in ("calibration", "electronic", "holdout", "sensitivity"))
    qy = charge(source, data["weak_shape"])
    qc = charge(target, data["weak_shape"])
    field = data["unit"]["atomic_electric_field_V_per_m"] / 100
    measured, stat, sys = (y[key] for key in ("magnitude_yb_mV_per_cm", "s_stat", "s_sys"))
    by, dby = y["stark_beta_yb_ea0_per_V_per_cm"], y["stark_beta_yb_width"]
    bc, dbc = e["stark_beta_cs_au"], e["stark_beta_cs_width_au"]
    a, da = e["yb_z_at_reference_weak_charge_ea0"], e["yb_z_width_ea0"]
    kcs, dk = e["cs_ea0_at_minusQ_over_N_equal_one"], e["cs_ea0_width"]
    qref = e["yb_reference_abs_Q"]
    hold, dh = h["wood_abs_SI_mV_per_cm"], h["wood_abs_SI_width"]
    # mV/cm cancels between the input and the output; beta(Cs) / field is in ea0/(V/cm).
    factor = field * (qc / target["N"]) * (qref / qy)

    def predict(reading, beta_y, coeff_c, beta_c, amplitude_y):
        return reading * beta_y * coeff_c * factor / (beta_c * amplitude_y)

    def prediction_box(k):
        # All denominators remain positive over the ranges used below.
        assert min(bc - k * dbc, a - k * da, kcs - k * dk, by - k * dby) > 0
        low = predict(measured - k * (stat + sys), by - k * dby, kcs - k * dk, bc + k * dbc, a + k * da)
        high = predict(measured + k * (stat + sys), by + k * dby, kcs + k * dk, bc - k * dbc, a - k * da)
        return [low, high]

    pred = predict(measured, by, kcs, bc, a)
    yb_direct = measured * by / 1000
    yb_template = a * qy / qref
    cs_template = 1000 * field * kcs * qc / target["N"] / bc
    cs_direct = hold * bc / (1000 * field)
    assert math.isclose(pred, yb_direct / yb_template * cs_template, rel_tol=1e-14)
    lower, upper = 0.0, 6.0
    assert prediction_box(upper)[1] > hold - upper * dh
    for _ in range(60):
        mid = (lower + upper) / 2
        if prediction_box(mid)[1] < hold - mid * dh:
            lower = mid
        else:
            upper = mid
    primary_boxes = []
    for k in [1, 2, 3]:
        lo, hi = prediction_box(k)
        primary_boxes.append({"width_factor": k, "predicted": [lo, hi],
                              "holdout": [hold-k*dh, hold+k*dh],
                              "holdout_min_minus_predicted_max": hold-k*dh-hi})

    observed_relative = cs_direct / yb_direct
    template_relative = (qc*kcs/target["N"]) / yb_template
    published = aux["cross_atom_2017_contact_per_minusQ_over_N_ea0"]
    pred_2017 = measured * by * field / bc * (published["Cs"] * qc / target["N"]) / (published["Yb"] * qy / source["N"])
    reduced = aux["yb_reduced_coefficients_table_III"]
    # An exact fit with freely varied effective q_p/q_n has a sign ambiguity in amplitude magnitudes.
    required_q_ratio = observed_relative / ((kcs / target["N"]) / (a / qref))
    def charge_solution(ratio):
        return (target["N"] - ratio * source["N"]) / (ratio * source["Z"] - target["Z"])

    def ytterbium_176_check(k):
        # (106,70) = 37/26*(104,70) - 7/13*(78,55) in (N,Z) order.
        geom_y, geom_c = 37/26, 7/13
        ylow, yhigh = (geom_y * (measured + sign*k*(stat+sys)) for sign in (-1, 1))
        convert = (geom_c * target["N"]) / (qref * field)
        clow = convert * (a-k*da) * (bc-k*dbc) * (hold-k*dh) / ((by+k*dby) * (kcs+k*dk))
        chigh = convert * (a+k*da) * (bc+k*dbc) * (hold+k*dh) / ((by-k*dby) * (kcs-k*dk))
        signed_difference = [ylow-chigh, yhigh-clow]
        low, high = signed_difference
        abs_difference = [0.0 if low <= 0 <= high else min(abs(low), abs(high)), max(abs(low), abs(high))]
        width = k * (h["yb176_stat"] + h["yb176_sys"])
        observed = h["yb176_existing_mV_per_cm"]
        return {"width_factor": k, "same_charge_sign_prediction": abs_difference,
                "opposite_charge_sign_prediction": [ylow+clow, yhigh+chigh],
                "repeat_holdout": [observed-width, observed+width]}

    relative_widths = (stat/measured, sys/measured, dby/by, dk/kcs, dbc/bc, da/a)
    return {
        "abs_weak_charges": {"Yb": qy, "Cs": qc},
        "source_observed_weak_ea0": yb_direct, "source_template_weak_ea0": yb_template,
        "target_observed_weak_ea0_using_electromagnetic_beta": cs_direct,
        "cs_abs_mV_per_cm_without_source_renormalization": cs_template,
        "source_fitted_scale": yb_direct/yb_template, "scale_required_by_heldout_cs": hold/cs_template,
        "yb_normalized_cs_mV_per_cm": pred, "heldout_minus_transferred_mV_per_cm": hold-pred,
        "target_scale_relative_to_source": hold/pred,
        "observed_Cs_over_Yb_weak_dipoles": observed_relative, "template_Cs_over_Yb_weak_dipoles": template_relative,
        "source_template_at_old_Q_needed_if_only_it_changes_ea0": a*pred/hold,
        "source_beta_needed_if_only_it_changes": by*hold/pred,
        "prediction_standard_width_linearized_assuming_all_independent": pred*math.sqrt(sum(v*v for v in relative_widths)),
        "boxes_mV_per_cm": primary_boxes,
        "first_joint_box_overlap_width_factor": (lower+upper)/2,
        "alternative_cs_beta_2024_prediction": pred*bc/aux["cs_beta_2024_au"],
        "alternative_smaller_reduced_yb_coefficient_prediction": pred*reduced["this_work"]/reduced["das_1997"],
        "single_paper_2017_contact_prediction": pred_2017,
        "if_fit_general_charge_qp_over_qn_using_both_readouts": [charge_solution(required_q_ratio), charge_solution(-required_q_ratio)],
        "already_measured_yb176_given_free_charges_mV_per_cm": [ytterbium_176_check(k) for k in (0, 1, 2)],
    }


def main():
    parser = argparse.ArgumentParser()
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument("--write", action="store_true")
    opt.add_argument("--check", action="store_true")
    args = parser.parse_args()
    calculated = compute(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    out = HERE / "results.json"
    if args.write:
        out.write_text(json.dumps(calculated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        assert json.loads(out.read_text(encoding="utf-8")) == calculated, "persistent results differ"
    assert calculated["boxes_mV_per_cm"][1]["holdout_min_minus_predicted_max"] > 0
    print("2927 transfer check passed", calculated["yb_normalized_cs_mV_per_cm"])


if __name__ == "__main__":
    main()
