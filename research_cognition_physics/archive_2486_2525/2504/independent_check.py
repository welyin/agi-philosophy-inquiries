"""Audit D0 counting denominators and ATLAS 13 TeV published jet-pull quadratic forms."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def survival(x, dof):
    z = math.sqrt(x/2)
    if dof == 3:
        return math.erfc(z)+2*z*math.exp(-z*z)/math.sqrt(math.pi)
    if dof == 4:
        return math.exp(-x/2)*(1+x/2)
    raise ValueError("only the two published degrees of freedom are used")


def critical(dof, tail):
    lower, upper = 0., 100.
    for _ in range(80):
        mid = (lower+upper)/2
        if survival(mid,dof) > tail:
            lower = mid
        else:
            upper = mid
    return (lower+upper)/2


def outer_interval(q0,q1,qcut,half_round=0.05):
    # Endpoints of necessary ||(1-a)r0+a r1|| <= sqrt(qcut),
    # allowing either true statistic within half of its printed 0.1 bin.
    c = math.sqrt(qcut)
    left = math.sqrt(q0-half_round)
    right = math.sqrt(q1+half_round)
    low = max(0.,(left-c)/(left+right))
    right = math.sqrt(q1-half_round)
    left = math.sqrt(q0+half_round) if right >= c else math.sqrt(q0-half_round)
    high = min(1.,(left+c)/(left+right))
    return low, high


def evaluate():
    # ATLAS, EPJC 78 847 (2018), table 5. The star denotes one augmented covariance.
    names = ["forward_W_angle","backward_W_angle","forward_b_angle","leading_W_pull_magnitude"]
    dofs = [3,3,3,4]
    base = [50.9,25.1,.7,24.8]
    star = [17.1,25.0,.3,11.1]
    flipped = [45.3,45.9,2.6,17.2]
    others = {"powheg_herwig7":[2.7,3.4,4.8,11.3],"mg5_pythia8":[6.8,6.7,2.0,17.6]}
    rows = {}
    intervals = []
    for name,d,b,n,f in zip(names,dofs,base,star,flipped):
        lim = critical(d,.05/4)
        interval = outer_interval(n,f,lim)
        intervals.append(interval)
        r0,r1 = math.sqrt(n),math.sqrt(f)
        rows[name] = {
            "dof":d, "base_nominal_chi2":b, "star_nominal_chi2":n,"star_flipped_chi2":f,
            "star_survival_from_rounded_nominal_flipped":[survival(n,d),survival(f,d)],
            "half_mixture_Q_range_if_only_the_two_norms_are_read":[(.5*r0-.5*r1)**2,(.5*r0+.5*r1)**2],
            "bonferroni_critical_Q":lim, "allowed_outer_interval_with_print_rounding":interval,
            "lower_bound_top_added_whitened_cov_eigenvalue_rounding_safe":
                max(0.,(b-.05)/(n+.05)-1),
            "lower_bound_sq_residual_share_in_added_cov_range_rounding_safe":
                max(0.,1-(n+.05)/(b-.05)),
        }
    lo,hi = max(v[0] for v in intervals),min(v[1] for v in intervals)
    assert 0<lo<.5<hi<1
    for i,n in enumerate(names):
        l,h=rows[n]["half_mixture_Q_range_if_only_the_two_norms_are_read"]
        if i in (0,1):
            assert l < rows[n]["bonferroni_critical_Q"] < h
    obs = [572,156]
    totals = [589,145]
    ttb = [519,132]
    return {
        "D0": {"luminosity_inverse_fb":5.3,"collision_energy_TeV":1.96,
               "observed_ge2_btags_four_and_ge5_jets":obs,"total_observed":sum(obs),
               "fitted_ttbar_expected_fraction_among_total_predictions":sum(ttb)/sum(totals),
               "observed_fsinglet_best":.56,"quoted_stat_syst":[.36,.22],
               "quadrature_of_printed_errors":math.hypot(.36,.22),
               "observed_FC_68pct_interval":[.179,.879],
               "expected_FC_lower_bounds_95_and_99pct":[.277,.011]},
        "ATLAS_13_TeV": {"luminosity_inverse_fb":36.1,"rows":rows,
            "conditional_simultaneous_outer_interval_for_flipped_fraction":[lo,hi],
            "additional_fixed_nominal_generators_unstarred_per_observable_p":
                {m:[survival(q,n) for q,n in zip(vals,dofs)] for m,vals in others.items()}}}


def rounded(x):
    if isinstance(x, dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):
        return [rounded(v) for v in x]
    return round(x,10) if isinstance(x,float) else x


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    report=json.dumps(rounded(evaluate()),sort_keys=True,indent=2)+"\n"
    path=Path(__file__).with_name("independent_results.json")
    if opts.check:
        if path.read_text(encoding="utf-8") != report:
            raise SystemExit("2504 independent results differ")
    else:
        with path.open("w",encoding="utf-8",newline="\n") as handle:
            handle.write(report)
    print("2504 independent",hashlib.sha256(report.encode("utf-8")).hexdigest()[:12])
