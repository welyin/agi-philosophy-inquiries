"""Independent-source constraints on Ga capture when daughter levels are resolved."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def binomial_probabilities(n,p):
    # Work from log PMFs to avoid underflow in the far tail.
    return [math.exp(math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)
                     +i*math.log(p)+(n-i)*math.log1p(-p)) for i in range(n+1)]


def threshold(prob_small,prob_large):
    low_cdf, high_cdf = 0., 0.
    best = (1.,0,1.,1.)
    for j,(small,large) in enumerate(zip(prob_small,prob_large)):
        low_cdf += small
        high_cdf += large
        error_small = max(0., 1-low_cdf)
        best = min(best, (max(error_small,high_cdf),j+1,error_small,high_cdf))
    return dict(zip(("worst_error","choose_large_if_count_at_least","small_to_large","large_to_small"),best))


def poisson_pmf(mean,stop):
    return [math.exp(-mean+i*math.log(mean)-math.lgamma(i+1)) for i in range(stop)]


def calculate():
    inp = load("inputs.json")
    other = load(inp["old_AB"])["whole_spectrum"]
    p1,p2 = (r[0] for r in other["same_known_flux_equal_rate_cases_e_other_sterile"])
    k = p1/p2
    base = inp["cr_sigma0"]
    tag = inp["all_excited_tag_design"]
    n, eff, fake = tag["fixed_total_counts"],tag["eff"],tag["fake"]
    models = []
    for t in inp["cr_total_candidates"]:
        remaining = k*t-base
        assert remaining>=0
        qA, qB = (1-base/value for value in (t,k*t))
        pA,pB = [fake+(eff-fake)*q for q in (qA,qB)]
        model = {"t_A":t,"t_B":k*t,"excited_residual_B":remaining,
                 "excited_A_and_B":[qA,qB],"fraction_excited_strength_retained":remaining/(t-base),
                 "observed_tag_prob_A_B":[pA,pB],
                 "tag_test_at_given_total":threshold(binomial_probabilities(n,pB),
                                                     binomial_probabilities(n,pA))}
        models.append(model)
    low = []
    for exposure in inp["ideal_low_ground_design_unosc_counts"]:
        means = [exposure*p for p in (p1,p2)]
        stop = math.ceil(max(means)+12*math.sqrt(max(means))+50)
        low.append({"ideal_unoscillated_ground_count":exposure,"means":means,
                    "test":threshold(*(poisson_pmf(m,stop) for m in means))})
    source = load(inp["old_response"])
    bins = [[round(v-inp["Q_EC_keV"]-level,4) for level in inp["levels_keV"]]
            for v in source["lines_keV"]]
    share = [w*s for w,s in zip(source["line_prob"],source["ga_relative_shape"])]
    b = inp["delayed_feed_fraction_design"]
    return {"required_ratio_k":k,"minimum_excited_fraction":1-k,"models":models,
            "initial_electron_kinetic_keV_approx_negative_means_closed":bins,
            "low_group_share_of_reference_inclusive_rates":sum(share[2:])/sum(share),
            "low_ground_necessary_unosc_count_for_5pct_each":
                .9*math.log(19)/(p1*math.log(p1/p2)+p2-p1),
            "low_ground_known_rates":low,
            "singular_high_175_to_gs_ratio_at_given_feed":b/(1-b)}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-8,abs_tol=1e-9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    out = calculate()
    if args.check:
        assert equal(out,load("results.json"))
        print("3730 excited-state positivity, tag counts, and low-energy holdout OK")
    else:
        (HERE/"results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
