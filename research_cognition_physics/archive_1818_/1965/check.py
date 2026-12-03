"""Retrospective BASE linewidth holdout and the setting-dependent detector degeneracy."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def estimate(wp, wh, qp, qh, fp, fh, r):
    gain = (qp*fp)/(qh*fh)
    q2_over_m = wp/(wh*gain)
    return gain, q2_over_m, q2_over_m/r, q2_over_m/(r*r), wh*r*gain


def calculate(data):
    widths = data["single_dip_FWHM_Hz"]
    quality = data["loaded_quality_factor"]
    frequency = data["resonator_frequency_Hz"]
    central, stat, systematic = data["cyclotron_pbar_over_Hminus"]
    all_fields = widths+quality+frequency+[[central, stat+systematic]]
    best = [x for x,_ in all_fields]
    gain, strength, charge, mass, heldout = estimate(*best)
    wp, wh, qp, qh, fp, fh, r = best
    boxes = {}
    for units in (1,2):
        all_corners = [estimate(*(x+units*sgn*err for sgn,(x,err) in zip(signs,all_fields)))
                       for signs in itertools.product((-1,1), repeat=len(all_fields))]
        # The antiproton single dip does not enter its equal-charge held-out prediction.
        pred = [row[4] for row in all_corners]
        boxes[str(units)] = {
            "charge_after_dividing_assumed_gain": [min(val[2] for val in all_corners),
                                                   max(val[2] for val in all_corners)],
            "heldout_prediction_Hz": [min(pred),max(pred)],
            "observed_heldout_Hz": [wp-units*widths[0][1],wp+units*widths[0][1]],
        }
    driven = {}
    for label, single, other in zip(("antiproton","hydride"),widths,data["double_dip_FWHM_Hz"]):
        w, e = single
        dw, de = other
        driven[label] = dict(half_single_Hz=w/2, measured_driven_Hz=dw,
                             residual_Hz=dw-w/2, one_rectangle_budget_Hz=de+e/2)
    # Start from a positive RLC working point and actually change the loaded component
    # values of the antiproton setting. Both measured circuit frequency and Q survive.
    t = data["competitor_charge_and_mass_scale"]
    inductance = .001  # illustrative henry, cancels in the ratios
    capacitance = 1/((2*math.pi*fp)**2*inductance)
    resistance = 2*math.pi*fp*qp*inductance
    shifted_l, shifted_c, shifted_r = inductance/t,capacitance*t,resistance/t
    assert math.isclose(1/(2*math.pi*math.sqrt(shifted_l*shifted_c)),fp)
    assert math.isclose(shifted_r/(2*math.pi*fp*shifted_l),qp)
    assert math.isclose((charge*t)**2/(mass*t)*shifted_r,charge**2/mass*resistance)
    # Empty loaded circuit: a known added capacitor and amplitude-ringdown time
    # recover L, Q and R without the held-out ion.
    dc=.04*capacitance
    f_plus=1/(2*math.pi*math.sqrt(inductance*(capacitance+dc)))
    recovered_l=(1/f_plus**2-1/fp**2)/(4*math.pi**2*dc)
    assert math.isclose(recovered_l,inductance)
    amplitude_decay_time=qp/(math.pi*fp)
    recovered_r=2*math.pi**2*fp**2*amplitude_decay_time*recovered_l
    assert math.isclose(recovered_r,resistance)
    equal_q_gain=(wp/wh)/r
    return dict(ratio_motion_antiproton_over_hydride=r,
                ratio_single_dip_widths=wp/wh, nominal_resistance_ratio=gain,
                corrected_q2_over_m_ratio=strength, conditional_charge_ratio=charge,
                conditional_mass_ratio=mass,
                measured_antiproton_width_Hz=wp, equal_charge_heldout_Hz=heldout,
                measured_minus_predicted_Hz=wp-heldout,
                equal_charge_required_detector_ratio=equal_q_gain,
                equal_charge_detector_relative_to_nominal=equal_q_gain/gain,
                marginal_boxes_nonprobabilistic=boxes,
                dressed_width_holdouts=driven,
                amplifier_matched_crossed_predictions_Hz={
                    "pbar_at_hydride_setting":wp/gain,
                    "hydride_at_pbar_setting":wh*gain,
                    "equal_charge_pbar_at_hydride_setting":wh*r},
                independent_resonator_tests={
                    "nominal_loaded_amplitude_ringdown_s":[qp/(math.pi*fp),qh/(math.pi*fh)],
                    "competitor_ratio_of_empty_impedance_for_identical_on_target_data":1/t,
                    "controlled_added_C_fraction_illustration":dc/capacitance,
                    "test_reference_frequency_Hz":f_plus,
                    "competitor_new_frequency_under_same_added_C_Hz":
                        1/(2*math.pi*math.sqrt(shifted_l*(shifted_c+dc)))},
                timing_seconds_one_ion=sum(data["readout_schedule_seconds"]))


def clean(x):
    if isinstance(x,dict):
        return {key:clean(v) for key,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    return round(x,12) or 0.


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(calculate(json.loads((HERE/"inputs.json").read_bytes())))
    wire=(json.dumps(result,indent=2)+"\n").encode()
    target=HERE/"results.json"
    if args.check:
        assert target.read_bytes()==wire,"1965 result changed"
    else:
        target.write_bytes(wire)
    print("1965 verified",hashlib.sha256(wire).hexdigest()[:12])
