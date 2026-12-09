"""High-field Cs cluster positions and identifiability of thermal atom-loss slopes."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent


def interval(center, error, widths=1):
    return [center-widths*error, center+widths*error]


def products(*intervals):
    # All magnitudes and coefficients in the protocol are positive.
    return [math.prod(bounds[0] for bounds in intervals), math.prod(bounds[1] for bounds in intervals)]


def intersection(intervals):
    lower = max(i[0] for i in intervals)
    upper = min(i[1] for i in intervals)
    return [lower, upper] if lower <= upper else None


def det(m):
    a, b, c = m
    return sum(a[i]*(b[(i+1)%3]*c[(i+2)%3]-b[(i+2)%3]*c[(i+1)%3]) for i in range(3))


def three_reads(q, fractions):
    orders = [3,4,5]
    heat = [Fraction(n-1,2*n) for n in orders]
    weights = [[1]*3, heat, [q**(n-1) for n in orders]]
    return [sum(i*j for i,j in zip(row,fractions)) for row in weights]


def calculate(data):
    c6_data = json.loads((HERE/data["prior_Cs_C6_file"]).read_text(encoding="utf-8-sig"))
    for key in data["prior_Cs_C6_path"]:
        c6_data = c6_data[key]
    mass = data["atom_mass_u"]*data["u_in_electron_masses"]
    vdw = (mass*c6_data[0])**0.25/2
    vdw_box = [(mass*val)**0.25/2 for val in interval(*c6_data)]
    anchors = data["anchors_2011"]
    prior = anchors[-1]
    anchor = [prior["length"],prior["error"]]
    measured = data["holdouts"]["high_field_pair"]
    coeff = data["four_pair_theory_2009"]
    deep = data["deep_four_to_three"]
    five = data["five_to_deep_four"]

    def allowed_scale(width):
        allowed = [interval(*anchor, width)]
        for r, record in zip(coeff, measured):
            allowed.append([x/r for x in interval(record["length"], record["error"], width)])
        return intersection(allowed)

    # Smallest common dilation of the three quoted data errors, with theoretical coefficients fixed.
    left, right = 0.0, 10.0
    for _ in range(70):
        mid = (left+right)/2
        if allowed_scale(mid) is None:
            left = mid
        else:
            right = mid

    sizes = [x["length"] for x in anchors]
    errors = [x["error"] for x in anchors]
    lower = max(a-da for a,da in zip(sizes,errors))
    upper = min(a+da for a,da in zip(sizes,errors))
    results = {"input_C6_center_halfwidth":c6_data,"r_vdW_a0":vdw,"r_vdW_a0_one_box":vdw_box,
        "trimer_over_r_vdW_separate_fields":[a/vdw for a in sizes],
        "all_four_fields_min_fractional_envelope_at_one_data_width":(lower-upper)/(lower+upper),
        "midpoint_a0_for_common_envelope":(lower+upper)/2,
        "2009_four_predictions_a0":[r*anchor[0] for r in coeff],
        "2009_min_common_error_dilation":right,"best_shared_a0":allowed_scale(right),
        "2013_predictions_a0":[anchor[0]*deep[0],anchor[0]*deep[0]*five[0]],
        "2013_reported_ratio_times_measured_four_center_a0":
        data["holdouts"]["scan_2013_five_to_four"][0]*data["holdouts"]["scan_2013_deep_four"][0],
        "boxes":{}}
    for n in data["error_widths"]:
        a3 = interval(*anchor,n)
        a4 = products(a3,interval(*deep,n))
        a5 = products(a4,interval(*five,n))
        reported4 = interval(*data["holdouts"]["scan_2013_deep_four"],n)
        reported5_by4 = interval(*data["holdouts"]["scan_2013_five_to_four"],n)
        exp5 = products(reported4,reported5_by4)
        results["boxes"][str(n)] = {"2009_two_positions_and_anchor_common_a0":allowed_scale(n),
            "2013_predicted_deep4_a0":a4,"2013_predicted_five_a0":a5,
            "2013_derived_five_outer_a0":exp5,"2013_prediction_intersects_each":
            [intersection([a4,reported4]) is not None,intersection([a5,exp5]) is not None],
            "2013_feasible_common_4_a0":intersection([a4,reported4]),
            "2013_feasible_shared_5over4":intersection([interval(*five,n),reported5_by4])}
    qblind = Fraction(str(data["density_ratio_blind"]))
    pure4 = [0,1,0]
    mixture = [Fraction(3,8),0,Fraction(5,8)]
    assert three_reads(qblind,pure4) == three_reads(qblind,mixture)
    for q in [Fraction(i,20) for i in range(1,21)]:
        matrix = [[1]*3,[Fraction(1,3),Fraction(3,8),Fraction(2,5)],[q*q,q**3,q**4]]
        assert det(matrix)==q*q*(q-1)*(5*q-3)/120
    def difference(q):
        return float(three_reads(q,mixture)[-1]-three_reads(q,pure4)[-1])
    candidates = [(6-math.sqrt(6))/10,(6+math.sqrt(6))/10]
    best = max(candidates,key=lambda q: abs(difference(q)))
    n0 = data["thermal_2013"]["n_peak_per_um3"]
    result_at_best = [float(three_reads(best,v)[-1]) for v in [pure4,mixture]]
    separation = abs(difference(best))
    results["density_test"] = {
        "equal_reduced_reads_total_heat_and_thinned_at_three_fifths":
        [float(x) for x in three_reads(qblind,mixture)],
        "density_ratios_stationary":candidates,"best_ratio":best,
        "blind_and_best_peak_density_per_um3":[n0*float(qblind),n0*best],
        "rates_pure4_mixture_at_best_relative_to_baseline":result_at_best,
        "gap_at_best":separation,"readout_halfwidth_if_others_exact":separation/2,
        "loss_channel_fractions_pure4":pure4,"loss_channel_fractions_mixture":[float(x) for x in mixture]}
    # Secondary design sensitivity: both candidates see the same measured density ratio
    # with a symmetric calibration interval. Their allowed intervals must not overlap.
    def finite_q_gap(halfwidth):
        return float(three_reads(best-halfwidth,pure4)[-1] -
                     three_reads(best+halfwidth,mixture)[-1])
    lo, hi = 0, .01
    for _ in range(60):
        mid = (lo+hi)/2
        if finite_q_gap(mid) > 0:
            lo = mid
        else:
            hi = mid
    results["density_test"]["max_q_halfwidth_perfect_other_reads"] = lo
    results["density_test"]["third_read_halfwidth_if_q_known_to_0p001"] = finite_q_gap(.001)/2
    assert results["boxes"]["2"]["2009_two_positions_and_anchor_common_a0"] is None
    assert results["boxes"]["1"]["2013_feasible_shared_5over4"] is not None
    assert 0.01 < separation < 0.02
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig")))
    path = HERE/"results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8-sig")) == result
        print("3717 verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
