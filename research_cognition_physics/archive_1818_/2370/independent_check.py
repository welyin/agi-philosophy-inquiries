"""All-start calibration needed for the two-zone prompt-electron comparison."""
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path
import sys


RESULTS = Path(__file__).with_name("independent_results.json")


def rounded(x):
    return float(f"{float(x):.11g}")


def double_ratio(cells):
    ih, il, oh, ol = cells
    return (oh/ih)/(ol/il)


def angle(incident, transferred):
    return math.degrees(math.acos(1 - 510.99895*transferred/(incident*(incident-transferred))))


def calibration_interval(s, delta, contamination, missing_weight):
    lower = max(0, (s-delta-contamination)/(1-contamination))
    upper = min(1, (s+delta)/(1-contamination))
    return ((1-missing_weight)*lower, (1-missing_weight)*upper+missing_weight)


def result():
    target = F("1.01005")
    s = F(".8")
    high, low, shift = F(19000000), F(1000000), F(6000)
    true = (high, low, high, low)
    baseline = tuple(s*n for n in true)
    shifted = tuple(n+sign*shift for n, sign in zip(baseline, (-1, 1, 1, -1)))
    rates = [n/t for n, t in zip(shifted, true)]
    assert all(0 <= rate <= 1 for rate in rates)
    for i, j in ((0,1), (2,3), (0,2), (1,3)):
        assert shifted[i]+shifted[j] == baseline[i]+baseline[j]
    assert target < double_ratio(shifted) < F("1.01953")
    r = high/low
    leakage = (target-1)/(r+target)
    assert double_ratio((high*(1-leakage), low+high*leakage, high, low)) == target
    n0 = math.ceil(math.log(.05)/math.log1p(-float(leakage)))
    assert 1-.05**(1/n0) < leakage < 1-.05**(1/(n0-1))

    t = math.sqrt(target)
    contam_max = float(s)*(1-1/t)
    spatial_max = float(s)*(t-1)/(1+float(s)*(t-1))
    delta_max = float(s)*(t-1)/(t+1)
    n_hoeffding = math.floor(math.log(8/.05)/(2*delta_max**2))+1
    for delta, c, f in ((delta_max,0,0), (0,contam_max,0), (0,0,spatial_max)):
        lower, upper = calibration_interval(float(s), delta, c, f)
        assert abs((upper/lower)**2 - float(target)) < 1e-13
    lo, hi = calibration_interval(float(s), .0005, .001, .001)
    expanded = F("1.00949035")
    te = math.sqrt(expanded)
    leakage_expanded = (expanded-1)/(r+expanded)
    n_expanded = math.ceil(math.log(.05)/math.log1p(-float(leakage_expanded)))
    assert (hi/lo)**2 < float(expanded)
    tags = []
    for incident, lower, upper in ((511,194.757,199.557), (1274,514.857,519.657)):
        tags.append({"gamma_rounded_keV": incident,
                     "new_energy_centers_deposit_range_keV": [lower, upper],
                     "independent_Ge_scattered_keV": [rounded(incident-upper), rounded(incident-lower)],
                     "central_free_electron_angle_degrees": [rounded(angle(incident,lower)), rounded(angle(incident,upper))]})
    return {"actual_GAGG_article": "arXiv:2608.05601, table 1 and sections 2.2, 3.1",
            "earlier_measured_same_material_662keV_gamma": "10.1016/j.apradiso.2016.06.030",
            "662keV_free_Compton_edge_keV": rounded(2*662**2/(510.99895+2*662)),
            "proposed_new_tags_separate_from_published_rows": tags,
            "no_oscillation_example_not_BEST_data": {
                "true_counts_IH_IL_OH_OL": list(map(int,true)), "accepted_counts": list(map(int,shifted)),
                "diagonal_efficiencies": [rounded(x) for x in rates], "double_ratio": rounded(double_ratio(shifted))},
            "one_way_I_H_migration": {"stipulated_true_high_to_low_ratio": int(r), "false_D_target": float(target),
                "conditional_migration_probability": rounded(leakage), "minimum_zero_errors_N_one_sided_95_percent": n0},
            "expanded_geometry_lower_threshold": {"false_D": float(expanded),
                "one_way_migration_fraction": rounded(leakage_expanded),
                "zero_errors_N_one_sided_95_percent": n_expanded,
                "contamination_only": rounded(float(s)*(1-1/te)),
                "uncovered_weight_only": rounded(float(s)*(te-1)/(1+float(s)*(te-1))),
                "absolute_statistical_halfwidth_only": rounded(float(s)*(te-1)/(te+1))},
            "diagonal_only_external_calibration_limits_at_s_0p8": {"max_contamination_other_terms_zero": rounded(contam_max),
                "max_uncovered_weight_other_terms_zero": rounded(spatial_max),
                "max_absolute_binomial_halfwidth_other_terms_zero": rounded(delta_max),
                "N_each_Hoeffding_simultaneous_four_95pct": n_hoeffding,
                "example_delta_c_f": [.0005,.001,.001], "example_lower": rounded(lo), "example_upper": rounded(hi),
                "example_max_false_double_ratio": rounded((hi/lo)**2)}}


if __name__ == "__main__":
    data = (json.dumps(result(), indent=2) + "\n").encode()
    if sys.argv[1:] == ["--check"]:
        assert RESULTS.read_bytes() == data
    elif sys.argv[1:]:
        raise SystemExit("Usage: independent_check.py [--check]")
    else:
        with RESULTS.open("xb") as out:
            out.write(data)
    print(hashlib.sha256(data).hexdigest()[:12])
