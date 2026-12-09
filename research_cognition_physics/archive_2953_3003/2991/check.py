"""A three-body anchor, a zero-range prediction and two distinct experimental checks."""
import argparse
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def root(f,low,high):
    left=f(low)
    assert left*f(high)<0
    for _ in range(80):
        mid=(low+high)/2
        if f(mid)*left>0:
            low=mid
        else:
            high=mid
    return (low+high)/2


def magnetic_length(field,c):
    # Eq. 26: factor (B-B_i) out of each denominator. The relative
    # pole shift k is common to both resonances at a given B (Eq. 22).
    background=c["bg_at_800_in_R6"]*(1+c["bg_relative_slope_per_G"]*(field-800))
    mean_length=2*math.pi/math.gamma(.25)**2
    ratio=background/mean_length
    k=ratio*(1-ratio)/(1+(1-ratio)**2)
    x=sum(d/(field-b) for d,b in zip(c["widths_G"],c["bare_B_G"]))
    result=background*c["R6_a0"]*(1-x/(1-k*x))
    # Independently evaluate the original sum with explicit mutual resonance shifts.
    shifts=[k*d for d in c["widths_G"]]
    pole_sum=0.
    for i in range(2):
        j=1-i
        d=field-c["bare_B_G"][i]
        denominator=d-shifts[i]-shifts[j]*d/(field-c["bare_B_G"][j])
        pole_sum+=c["widths_G"][i]/denominator
    assert math.isclose(result,background*c["R6_a0"]*(1-pole_sum),rel_tol=4e-14)
    return result


def compute():
    inp=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    c=inp["cs"]
    lm=inp["two_body_map"]
    li=inp["li"]
    s=root(lambda v:v*math.cosh(math.pi*v/2)-8/math.sqrt(3)*math.sinh(math.pi*v/6),.8,1.3)
    scale=math.exp(math.pi/s)
    prediction=c["ground_a0"]*scale
    param_sigma=c["ground_sigma_total_a0"]*scale
    inverse=lambda length:root(lambda field:magnetic_length(field,lm)-length,*lm["inversion_branch_G"])
    hold=c["excited_a0"]
    ratio=hold/c["ground_a0"]
    cov_extrema=[math.hypot(math.hypot(c["excited_sigma_thermalfit_a0"],scale*c["ground_sigma_thermalfit_a0"]),
                          c["excited_sigma_map_a0"]+sign*scale*c["ground_sigma_map_a0"]) for sign in (-1,1)]
    # The upper and lower extremes let the two mapping errors correlate anywhere in [-1,1];
    # the two thermal fits are treated as independent for this sensitivity check only.
    twist=inp["three_body_phase_counterexample_radians"]
    counter=root(lambda x:s*math.log(x)+twist*(1-1/x)-math.pi,2.,40.)
    check_fields=[c["ground_field_G"],c["excited_fitted_threshold_field_G"],c["finite_T_loss_peak_approximate_G"]]
    cs=dict(hyperangular_root=s,scale=scale,energy_scale_at_unitarity=scale**2,
            prior_2011_only_predicted_a0=c["prior_2011_ground_a0"]*scale,
            prior_2011_only_prediction_sigma_a0=c["prior_2011_ground_sigma_a0"]*scale,
            prior_2011_only_threshold_field_G=inverse(c["prior_2011_ground_a0"]*scale),
            predicted_scattering_length_a0=prediction,anchor_only_sigma_a0=param_sigma,
            measured_minus_predicted_a0=hold-prediction,
            observed_length_ratio=ratio,shortfall_fraction=1-ratio/scale,
            discrepancy_in_published_ratio_sigmas=(scale-c["published_ratio"])/c["published_ratio_sigma"],
            sigma_of_length_residual_sensitivity_to_unknown_map_correlation_a0=cov_extrema,
            threshold_field_from_prior_two_body_map_G=inverse(prediction),
            anchor_only_field_range_G=[inverse(prediction-param_sigma),inverse(prediction+param_sigma)],
            two_body_map_checks_a0=[magnetic_length(b,lm) for b in check_fields],
            error_of_two_body_formula_versus_M2012_at_two_quoted_fields_fraction=[
              abs(magnetic_length(b,lm)/a-1) for b,a in zip(check_fields,[c["ground_a0"],hold])],
            ground_and_excited_lengths_in_vdW_units=[-v/c["vdW_length_a0"] for v in (c["ground_a0"],hold)],
            first_excited_ratio_with_variable_short_range_phase=counter,
            same_anchor_alternative_a0=counter*c["ground_a0"])
    assert max(cs["error_of_two_body_formula_versus_M2012_at_two_quoted_fields_fraction"])<.005
    assert cs["anchor_only_field_range_G"][0]<cs["threshold_field_from_prior_two_body_map_G"]<cs["anchor_only_field_range_G"][1]
    lithium=dict(excited_atom_dimer_observed_minus_published_prediction_G=
                 li["atom_dimer_observed_approximate_G"]-li["atom_dimer_prediction_G"],
                 ground_atom_dimer_observed_minus_published_prediction_G=
                 li["ground_atom_dimer_observed_approximate_G"]-li["ground_atom_dimer_predicted_G"],
                 calibration_largest_to_smallest_abs_length=max(map(abs,li["pair_lengths_12_23_13_a0_at_895G"]))/
                     min(map(abs,li["pair_lengths_12_23_13_a0_at_895G"])))
    return dict(Cs=cs,Li=lithium)


def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            same(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            same(x,y)
    else:
        assert math.isclose(a,b,abs_tol=1e-10,rel_tol=3e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=compute()
    dest=HERE/"results.json"
    if args.write:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        same(result,json.loads(dest.read_text(encoding="utf8")))
        print("2991 Efimov scaling, two-channel field inversion, covariance sensitivity and Li holdout verified.")

