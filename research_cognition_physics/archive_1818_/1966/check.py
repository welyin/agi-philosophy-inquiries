"""Recompute KLOE tag transfer without learning the positive-channel rate from the test tag."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def sigma(row):
    return math.hypot(row["stat"],row["syst"])


def bounds(row, k):
    return row["BR"]-k*sigma(row),row["BR"]+k*sigma(row)


def tag_ratio(mode,k):
    train,test = mode
    train_lo,train_hi = bounds(train,k)
    test_lo,test_hi = bounds(test,k)
    return test_lo/train_hi,test_hi/train_lo


def rounding(row):
    factors,half = row["acceptance_and_corrections"],row["half_printed_unit"]
    low = math.prod(v-h for v,h in zip(factors,half))
    high = math.prod(v+h for v,h in zip(factors,half))
    return low,high


def calculate(data):
    tri,two = data["three_pion"],data["two_pion"]
    train,test = tri
    eff = [math.prod(row["acceptance_and_corrections"]) for row in tri]
    acceptance_ranges = [rounding(r) for r in tri]
    reconstructed = [row["signal"]/row["tags"]/e for row,e in zip(tri,eff)]
    for row,(lo,hi) in zip(tri,acceptance_ranges):
        assert row["signal"]/row["tags"]/hi < row["BR"] < row["signal"]/row["tags"]/lo
    common = train["signal"] * test["tags"]/train["tags"]
    transferred = common*eff[1]/eff[0]
    rounded_range = [common*acceptance_ranges[1][0]/acceptance_ranges[0][1],
                     common*acceptance_ranges[1][1]/acceptance_ranges[0][0]]
    omission = transferred*train["acceptance_and_corrections"][1]/test["acceptance_and_corrections"][1]
    old,new = data["old_closure"],data["new_inclusive_three_pion"]
    sum_complement = 1-sum(old["components"])
    assert abs(sum_complement-old["published_remaining"]) < 0.0001
    central_delta = old["published_remaining"]-new["BR"]
    extra_boxes, ratio_boxes = {}, {}
    for k in (1,2):
        c3,c2 = tag_ratio(tri,k),tag_ratio(two,k)
        ratio_boxes[str(k)] = {"three_pion_tag_ratio":c3,"double_ratio":[c3[0]/c2[1],c3[1]/c2[0]]}
        extra_boxes[str(k)] = [max(0,central_delta-k*(old["published_sigma"]+sigma(new))),
                               central_delta+k*(old["published_sigma"]+sigma(new))]
    # Diagonal future records for each orientation remain identical under which-arm dephasing.
    # The two allowed bases for net charge zero are the opposite assignments to L and R.
    def prob_analyzer(coherence,phase):
        return (1+coherence*math.cos(phase))/2
    assert all(0 <= prob_analyzer(c,p) <= 1 for c in (0,1) for p in (0, math.pi))
    return {"effective_response_mu_pi":eff,"BR_reconstructed_with_printed_factors":reconstructed,
        "test_yield_from_mu_tag_raw":transferred,"test_yield_print_rounding_only":rounded_range,
        "test_yield_from_published_mu_BR":test["tags"]*eff[1]*train["BR"],
        "actual_test_fit":[test["signal"],test["fit_error"]],"residual_observed_minus_predicted":test["signal"]-transferred,
        "same_transfer_omitting_the_tag_bias_ratio":omission,
        "ratios":{"three_pion":test["BR"]/train["BR"],"two_pion":two[1]["BR"]/two[0]["BR"],
                  "double":(test["BR"]/train["BR"])/(two[1]["BR"]/two[0]["BR"]),"boxes":ratio_boxes},
        "two_pion_BR_difference_and_sigma_with_published_correlation":[two[1]["BR"]-two[0]["BR"],
          math.sqrt(sigma(two[1])**2+sigma(two[0])**2-2*data["two_pion_published_tag_correlation"]*sigma(two[1])*sigma(two[0]))],
        "chronological_holdout":{"old_central_from_printed_five":sum_complement,
          "published_old_remaining":old["published_remaining"],"direct_2014":new["BR"],
          "difference":central_delta,"possible_sd_of_difference_from_unknown_correlation":
          [abs(old["published_sigma"]-sigma(new)),old["published_sigma"]+sigma(new)],
          "possible_nonnegative_extra_rate_given_common_normalization":extra_boxes},
        "which_arm_counterexample":{"opposite_sign_assignment_probabilities":[0.5,0.5],
          "hypothetical_aligned_exchange_projector_pure_or_marked":[prob_analyzer(c,0) for c in (1,0)]}}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [clean(v) for v in x]
    if isinstance(x,float):
        return round(x,11) or 0.0
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(calculate(read("inputs.json")))
    packed=(json.dumps(result,indent=2,ensure_ascii=False)+"\n").encode()
    if args.check:
        assert result==read("results.json"),"stored result differs"
    else:
        (HERE/"results.json").write_bytes(packed)
    print("1966",hashlib.sha256(packed).hexdigest()[:12],"test yield",result["test_yield_from_mu_tag_raw"])
