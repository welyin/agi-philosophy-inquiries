"""Cross-mineral transfer of an explicit axial law and balance controls."""
import argparse
import itertools
import json
import math
from pathlib import Path


def compute():
    # Rutile, Dmitriev & Chesnokov; quartz, Ogi et al. / Heyl.
    mass_kg, signed_ug, rms_ug = .002876, -.20, .10
    v_parallel, v_basal = 10940., 8014.
    quartz = (105.46-86.76)/86.76
    relative_stiffness = (v_parallel/v_basal)**2-1
    tilt = math.radians(14.)
    smin, smax = math.cos(2*tilt), math.cos(tilt)**2
    def transferred(ug, s):
        return (ug*1e-9/mass_kg)/(relative_stiffness*s)*quartz
    envelope = [transferred(ug,s) for ug,s in
                itertools.product([signed_ug-rms_ug, signed_ug+rms_ug], [smin,smax])]
    central = [transferred(signed_ug,s) for s in [smin,smax]]
    quartz_mean_precision = 4e-9
    excluded_rutile_scale_if_quartz_threshold = (quartz_mean_precision/quartz) * relative_stiffness*smax*mass_kg*1e9
    force = abs(signed_ug)*1e-9*9.80665
    earth_radius = 6.371e6
    def differenced(times, orientations, orientation_signal, curvature):
        # estimator mean of A minus mean of B.
        obs = [12 + .4*t + curvature*t*t + o*orientation_signal for t,o in zip(times, orientations)]
        return sum(v for v,o in zip(obs,orientations) if o)/2 - sum(v for v,o in zip(obs,orientations) if not o)/2
    first = differenced(range(4),[1,0,0,1],.2,.07)
    second = differenced(range(4,8),[0,1,1,0],.2,.07)
    assert math.isclose((first+second)/2,.2)
    return {"rutile_signal_relative":signed_ug*1e-9/mass_kg, "rutile_quoted_rms_ug":rms_ug,
            "primary_axis_stiffness_ratio_minus_one":relative_stiffness,
            "rutile_direction_projection_interval":[smin,smax],
            "central_toy_law_predicts_quartz_relative":central,
            "one_rms_input_and_orientation_ranges_quartz":[min(envelope),max(envelope)],
            "quartz_mean_precision_as_transfer_threshold_predicts_abs_rutile_ug_at_most":
            excluded_rutile_scale_if_quartz_threshold,
            "rutile_force_equivalent_nN":force*1e9, "if_vertical_field_100_V_m_charge_difference_pC":force*1e12/100,
            "earth_gradient_equivalent_heights_m":{
                "rutile_central":abs(signed_ug)*1e-9/mass_kg*earth_radius/2,
                "quartz_best_precision":1e-9*earth_radius/2,
                "quartz_mean_precision":quartz_mean_precision*earth_radius/2},
            "designed_ABBA_BAAB_for_true_point_two_quadratic_drift":[first,second,(first+second)/2]}


def rounded(value):
    if isinstance(value,dict):
        return {k:rounded(v) for k,v in value.items()}
    if isinstance(value,list):
        return [rounded(v) for v in value]
    return float(format(value,".9g")) if isinstance(value,float) else value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=rounded(compute())
    target=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8"))==result
        print("3118 independent orientation, cross-mineral transfer and control reversals verified")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

