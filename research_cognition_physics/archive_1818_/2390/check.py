"""Six real NA48/2 cells; exact fixed-margin test conditional on fixed responses."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def fixed_margin_tails(row_e, row_mu, plus, observed, odds):
    lower = max(0, plus-row_mu)
    upper = min(row_e, plus)
    assert lower <= observed <= upper and odds > 0

    def ratio(x):
        return odds*(row_e-x)*(plus-x)/((x+1)*(row_mu-plus+x+1))

    left, right = lower, upper
    while left < right:
        mid = (left+right)//2
        if ratio(mid) >= 1:
            left = mid+1
        else:
            right = mid
    mode = left
    mass = [0.0]*(upper-lower+1)
    mass[mode-lower] = 1.0
    for x in range(mode,upper):
        mass[x+1-lower] = mass[x-lower]*ratio(x)
    for x in range(mode-1,lower-1,-1):
        mass[x-lower] = mass[x+1-lower]/ratio(x)
    norm = math.fsum(mass)
    i = observed-lower
    return math.fsum(mass[:i+1])/norm, math.fsum(mass[i:])/norm


def compute():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    rows = cfg["rows"]
    raw = {k:v[0] for k,v in rows.items()}
    responses = {k:a*t*(1+b/100) for k,(n,a,b,t) in rows.items()}
    yields = {k:n/responses[k] for k,n in raw.items()}
    flux = {j:yields[j+"+"]/yields[j+"-"] for j in ("e","mu","pi")}
    pred = {j:raw[j+"+"]*responses[j+"-"]/(responses[j+"+"]*flux["pi"])
            for j in ("e","mu")}
    raw_odds = raw["e+"]*raw["mu-"]/(raw["e-"]*raw["mu+"])
    response_odds = responses["e+"]*responses["mu-"]/(responses["e-"]*responses["mu+"])
    observed_ratio = raw_odds/response_odds
    assert math.isclose(observed_ratio,flux["e"]/flux["mu"])
    # Scalar row and column factors are admissible nuisance parameters.
    changed_responses = {k:v*(2 if k.startswith("e") else 3)*(4 if k.endswith("+") else 5)
                         for k,v in responses.items()}
    changed_odds = changed_responses["e+"]*changed_responses["mu-"]/(
        changed_responses["e-"]*changed_responses["mu+"])
    assert math.isclose(changed_odds,response_odds)

    def tails(theta):
        return fixed_margin_tails(raw["e+"]+raw["e-"], raw["mu+"]+raw["mu-"],
                                  raw["e+"]+raw["mu+"], raw["e+"], response_odds*theta)

    def tail_endpoint(use_left):
        lo, hi = .75, 1.25
        for _ in range(34):
            mid = (lo+hi)/2
            left, right = tails(mid)
            if (left > .025 if use_left else right < .025):
                lo = mid
            else:
                hi = mid
        return (lo+hi)/2

    left,right = tails(1.0)
    ci = [tail_endpoint(False),tail_endpoint(True)]
    assert ci[0]<1<observed_ratio<ci[1]
    assert math.isclose(tails(ci[0])[1],.025,abs_tol=1e-8)
    assert math.isclose(tails(ci[1])[0],.025,abs_tol=1e-8)
    # A small exact symmetric table independently checks inclusive tails.
    assert all(math.isclose(v,5/6) for v in fixed_margin_tails(2,2,2,1,1))
    systematic_inputs = cfg["erratum_mu_over_e_ratio_stat_syst"]
    published_ratio = systematic_inputs["minus"][0]/systematic_inputs["plus"][0]
    plus, minus = systematic_inputs["plus"], systematic_inputs["minus"]
    sigma_stat = math.hypot(plus[1]/plus[0], minus[1]/minus[0])
    sys1, sys2 = plus[2]/plus[0], minus[2]/minus[0]
    def rdict(vals): return {k:round(v,8) for k,v in vals.items()}
    return {"relative_exposure_inferred_by_mode":rdict(flux),
            "negative_charge_count_holdouts_from_pi_and_positive_charge":rdict(pred),
            "observed_negative_counts":{"e":raw["e-"],"mu":raw["mu-"]},
            "response_odd_ratio":round(response_odds,9),
            "raw_count_odd_ratio":round(raw_odds,9),
            "corrected_e_over_mu_double_ratio_plus_over_minus":round(observed_ratio,9),
            "published_corrected_rate_double_ratio":round(published_ratio,9),
            "published_first_order_log_SD_extrema_over_systematic_correlations":
                [round(math.hypot(sigma_stat,x),9) for x in (abs(sys1-sys2),sys1+sys2)],
            "p_two_times_smaller_inclusive_tail_fixed_response":round(min(1,2*min(left,right)),8),
            "central_95_conditional_rate_ratio_fixed_response":[round(x,8) for x in ci],
            "minimum_uniform_log_response_change_to_absorb_central_contrast":
                round(abs(math.log(observed_ratio))/4,9)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(compute(),indent=2)+"\n").encode()
    dest = HERE/"results.json"
    if args.check or dest.exists():
        if dest.read_bytes()!=payload:
            raise ValueError("2390 conditional results differ")
    else:
        with dest.open("xb") as fh:
            fh.write(payload)
    print("2390",hashlib.sha256(payload).hexdigest()[:12])
