"""Three outcomes of a scalar write, a scalar read and an emitted neutral-pair tag."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf8"))


def poisson_moment(mean, order):
    # Raw moments obey the falling-factorial recurrence for a Poisson count.
    stirling = [1]
    for _ in range(order):
        following = [0]*(len(stirling)+1)
        for groups, count in enumerate(stirling):
            following[groups] += groups*count
            following[groups+1] += count
        stirling = following
    return math.fsum(c*mean**j for j,c in enumerate(stirling))


def calculate():
    cfg = read("inputs.json")
    old = read(cfg["gate_data"])
    source = read(cfg["all_occupations"])
    pointer = read(cfg["two_pointer_menu"])
    t = cfg["late_T"]
    n = cfg["selected_parent_n"]
    row = next(row for row in old["rows"] if row["n"] == n)
    mean = source["source_mean_number_upper"]
    nominal_yy = pointer["times"][str(float(t))]["one_field"]["YY"]
    poisson9 = poisson_moment(mean,9)
    assert abs(poisson_moment(mean,2)-mean*(1+mean)) < 1e-14
    result = {"ninth_occupation_moment_upper":poisson9,
              "unselected_YY_free":nominal_yy,
              "tagged_YY_leading":-nominal_yy,
              "X_minus_given_tag_leading":(1+math.exp(-2*old["total_mean_higgs_number"]))/2,
              "models":{}}
    for key in ("A","B"):
        norm = math.sqrt(source["models"][key]["all_momentum_Ksup2_upper"])
        amplitude = math.sqrt(row["expected_mode_number"]*row[key]["conditional_first_order"])
        scale = cfg["amplitude_relative_numerical_margin"]
        rem = (2*math.sqrt(2)*norm*t)**3*math.sqrt(poisson9)/6
        alo, ahi = amplitude*(1-scale)-rem, amplitude*(1+scale)+rem
        assert 0 < alo < ahi
        conditioned_distance = 2*rem/alo
        # Variation in the first-order norm does not rotate the scalar/control vector.
        c = -nominal_yy
        err = 2*conditioned_distance+cfg["registered_field_score_error"]
        joint = {}
        for i,j in [(1,1),(1,-1),(-1,1),(-1,-1)]:
            prior = (1+i*j*c)/4
            delta = conditioned_distance+cfg["registered_field_score_error"]
            joint[f"{i},{j}"]=[alo**2*(prior-delta),ahi**2*(prior+delta)]
        # This calibration applies conditional on the retained signs and material.
        relative_loss = cfg["tag_relative_efficiency_variation"]
        true_accept = cfg["nominal_efficiency"]*(1-relative_loss)*alo**2
        bias = (2*relative_loss/(1-relative_loss)
                + 2*cfg["false_tag_probability_per_start_upper"]/true_accept
                + cfg["conditional_sign_read_error"])
        sample_size = cfg["accepted_samples"]
        expected = cfg["independent_starts"]*true_accept
        assert expected >= 2*sample_size
        halfwidth = cfg["statistical_halfwidth"]
        statistical_failure = 2*math.exp(-sample_size*halfwidth**2/2)
        assert sample_size/4 > math.log(10000) and statistical_failure < 0.0099
        # A result-dependent detector can give the opposite apparent sign.
        spurious = (0.5*(1+c)-(1-c))/(0.5*(1+c)+(1-c))
        assert c-err-bias-halfwidth > 0 and spurious < 0
        result["models"][key]={
            "calibrated_true_accept_lower":true_accept,
            "calibrated_systematic_bias_upper":bias,
            "sign_lower_at_registered_exposure":c-err-bias-halfwidth,
            "sampling_failure_excluding_count_shortfall":statistical_failure,
            "count_shortfall_log_probability_upper":-sample_size/4,
            "sign_if_efficiencies_half_for_plus_one_for_minus":spurious,
            "leading_inclusive_tag_probability":amplitude**2,
            "cubic_amplitude_remainder":rem,
            "controlled_tag_probability":[alo**2,ahi**2],
            "tag_conditioned_half_trace_upper":conditioned_distance,
            "YY_given_tag_interval":[c-err,c+err],
            "joint_probabilities_Y_early_Y_late_and_tag":joint,
            "tag_rate_relative_to_exclusive":amplitude**2/row[key]["all_start_exact_probability"][0],
            "sufficient_trials_99_percent_for_one_true_tag":math.ceil(math.log(0.01)/math.log1p(-alo**2))}
    return result


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            compare(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y):
            compare(a,b)
    elif isinstance(x,int):
        assert x==y
    else:
        assert math.isclose(x,y,rel_tol=5e-11,abs_tol=1e-60)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    res=calculate()
    if parser.parse_args().check:
        compare(res,read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")
    print("2895 tagged coherent control, full Poisson remainder and joint probabilities passed")

