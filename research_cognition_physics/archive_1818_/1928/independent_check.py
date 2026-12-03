"""CLEO tagged 1S validation and a conditional Lambda multiplicity holdout."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def profile(rows):
    (a, stat_a, sys_a), (b, stat_b, sys_b) = rows
    sa, sb = math.hypot(stat_a,sys_a), math.hypot(stat_b,sys_b)
    meet = (b-a)/(sa+sb)
    ratio = a/b
    rectangles = {}
    for r in [1,2]:
        lower = (a-r*sa)/(b+r*sb)
        upper = (a+r*sa)/(b-r*sb)
        assert lower<=ratio<=upper
        rectangles[str(r)] = [round(lower,9),round(upper,9)]
    assert abs((a+meet*sa)-(b-meet*sb)) < 1e-14
    return {"central": round(ratio,9), "box_ratio":rectangles,
            "equal_means_minimum_common_halfwidth":round(abs(meet),9),
            "two_width_minimum_relative_multiplier_to_radiative_if_below":
                round(max(1.,(b-2*sb)/(a+2*sa)),9)}


def run():
    # PRD74,012003 Table III: all inputs here are percentage points, not fractions.
    tagged = {"Field":[2.9,.3,2.93,.01], "GS":[2.5,.3,2.45,.01]}
    tag_rows = {}
    for k,(a,b,c,d) in tagged.items():
        tag_rows[k]={"tagged_1s":a,"tagged_stat":b,"on_peak_1s_PP_off_resonance_ISR":c,
                     "on_peak_stat":d,"tagged_minus_peak_percentage_points":round(a-c,5)}
    # PRD76,012005 Table V: per-event enhancement relative to continuum with same tag.
    enhancement = {"1S":[[1.86,.25,.03],[2.668,.027,.051]],
                   "2S_inclusive_of_cascades":[[1.98,.27,.08],[2.333,.019,.021]],
                   "3S_inclusive_of_cascades":[[2.18,.36,.02],[2.128,.021,.010]]}
    data = {label: profile(rows) for label,rows in enhancement.items()}
    assert data["1S"]["box_ratio"]["2"][1]<1
    low,hi=.05*enhancement["1S"][0][0],.05*enhancement["1S"][1][0]
    assert 0 < low < hi < 1
    return {"round":1928,"CLEO_tagged_1s_vs_on_peak":tag_rows,
            "direct_photon_fit_windows":{"GS":[.65,.92],"Field":[.4,.95]},
            "Lambda_enhancement_inputs_gg_gamma_then_ggg":enhancement,
            "Lambda_ratio_profiles":data,
            "distinct_conditional_pair_probability_example":{"continuum":.05,"photon_tagged":low,
                                                             "three_gluon":hi,"common_gain_competitor":hi},
            "sources":["https://doi.org/10.1103/PhysRevD.74.012003",
                       "https://doi.org/10.1103/PhysRevD.76.012005"]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    wire=(json.dumps(run(),sort_keys=True,indent=2)+"\n").encode()
    output=HERE/"independent_results.json"
    if args.check:
        if wire!=output.read_bytes():
            raise SystemExit("comparison failed")
    else:
        output.write_bytes(wire)
    print(hashlib.sha256(wire).hexdigest()[:12])
