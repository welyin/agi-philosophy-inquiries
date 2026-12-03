"""Compare two real charged-kaon production/tagging systems. No event-level data are assumed."""
import argparse
import hashlib
import json
from math import hypot, sqrt
from pathlib import Path

# KLOE 0712.3841 Tables 1--4. "tag" refers to the other kaon.
TAGS = [
    ("K+mu2", 21319804, 101733, 55919, .9694, .9756, .0957, .0815, .6661),
    ("K+pi2",  7220354,  34109, 18999, 1.0137, 1.0210, .0989, .0848, .6661),
    ("K-mu2", 21874232, 108125, 59730, .9884, .9963, .0983, .0841, .6605),
    ("K-pi2",  6904949,  33887, 18923, 1.0328, 1.0371, .1008, .0867, .6605),
]


def rounded(**quantities):
    return {key: round(value, 9) for key, value in quantities.items()}


def calculate():
    tag_results = {}
    for tag, pairs, electron, muon, ae, am, ee, em, external_ratio in TAGS:
        response = (em / ee) * (ae / am)
        local_e = electron * ae / (pairs * ee)
        local_m = muon * am / (pairs * em)
        external_muon_yield = external_ratio * electron * response
        assert abs(local_m/local_e - muon/(response*electron)) < 1e-12
        tag_results[tag] = rounded(electron_signal=electron, muon_signal=muon, tags=pairs,
                                   response=response, observed_ratio=local_m/local_e,
                                   external_muon_prediction=external_muon_yield,
                                   fractional_difference=muon/external_muon_yield-1)

    be, bm = .04965, .03233
    ve, vm, cov = .2780e-6, .1510e-6, .1268e-6
    r = bm/be
    sigma_r = sqrt(vm + r**2*ve - 2*r*cov) / be
    r_published, se_published = .6511, .0064
    na, se_na = .663, hypot(.003, .001)
    residual = na-r_published
    z = residual / hypot(se_na, se_published)
    covariance = rounded(ratio_from_central=r, rho=cov/sqrt(ve*vm), ratio_se=sigma_r,
                         published_rho=.627, published_ratio=r_published,
                         published_ratio_se=se_published,
                         cross_experiment_difference=residual, benchmark_z=z)
    assert abs(covariance["rho"] - .61888) < 1e-5 and 1.6 < z < 1.8

    # Same positive charge, at the same published nominal charged-kaon lifetime.
    # Anchor is the bare measured pi+pi0 branching fraction, before global constrained fits.
    bpi, se_pi = .2065, hypot(.0005, .0008)
    ratio_to_pi, se_ratio_to_pi = .1636, hypot(.0008, .0004)
    mu_positive, se_mu_positive = .03241, hypot(.00037, .00026)
    prediction = bpi * ratio_to_pi
    difference = prediction - mu_positive
    dr, dbpi = bpi*se_ratio_to_pi, ratio_to_pi*se_pi
    s_all = dr+dbpi+se_mu_positive
    s_blocks = hypot(dr, dbpi+se_mu_positive)
    s_independent = hypot(dr, dbpi, se_mu_positive)
    # Sharp simultaneous marginal box; no Gaussian or covariance hypothesis.
    cross = se_pi * se_ratio_to_pi
    box_touch = 2*difference / (s_all + sqrt(s_all**2 - 4*cross*difference))
    def min_box_residual(k):
        return (bpi-k*se_pi)*(ratio_to_pi-k*se_ratio_to_pi) - (mu_positive+k*se_mu_positive)
    assert min_box_residual(1)>0 and abs(min_box_residual(box_touch)) < 1e-14
    absolute = rounded(predicted=prediction, directly_tagged=mu_positive, diff=difference,
                       required_rescale=mu_positive/prediction, all_correlations_max_se=s_all,
                       standardized_min_all_correlations=difference/s_all,
                       na_independent_max_se=s_blocks, standardized_min_na_independent=difference/s_blocks,
                       hypothetical_all_independent_se=s_independent, exact_box_touch=box_touch,
                       residual_at_one_width_box=min_box_residual(1))
    assert abs(difference - .0013734) < 1e-15

    # Counterfactual gate on EXTRA radiative photons in the K rest frame.
    # Source fractions are simulation-based, inside the inclusive semileptonic widths.
    he, hm = .028, .001
    loss = (na-r_published)/(na*he-r_published*hm)
    r_at_full_veto = r_published*(1-hm)/(1-he)
    assert abs(r_published*(1-loss*hm)/(1-loss*he)-na) < 1e-12 and 0 < loss < 1
    return {"kloe_source":"arXiv:0712.3841v3, tables 1-4 and section 8",
            "absolute_pi2_source":"arXiv:0804.4577v2, equation (5)",
            "na48_source":"hep-ex/0702015v2, corrected tables and equations (22)-(24)",
            "four_charge_matched_tagged_samples":tag_results, "covariance":covariance,
            "positive_charge_absolute_holdout":absolute,
            "radiation_gate_example":rounded(full_veto_ratio=r_at_full_veto,
                common_rejection_fraction_to_central_na=loss, electron_hard_fraction=he, muon_hard_fraction=hm),
            "scope":"Counts are fitted yields; efficiencies are rounded and share control errors. "
                    "Variance bounds are first-order, conditional on inclusive definitions and published marginals."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), ensure_ascii=False, indent=2) + "\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert data == path.read_bytes()
    else:
        with path.open("xb") as target:
            target.write(data)
    print(hashlib.sha256(data).hexdigest()[:12])
