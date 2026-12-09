"""Two sign-sensitive production mechanisms with held experimental comparisons."""
import argparse
from fractions import Fraction as F
import json
import math
from pathlib import Path

OUT=Path(__file__).with_name("independent_results.json")
PRODUCTION={
    "tHq":tuple(F(x) for x in ["2.63","3.58","-5.21","71"]),
    "tHW":tuple(F(x) for x in ["2.91","2.31","-4.22","15.6"]),
}
INTERVALS=[(-.9,-.7),(.7,1.1)]
EARLY_FIXED_VECTOR=[(-.9,-.5),(1.0,2.1)]


def predictions(t):
    def row(mode):
        top, vector, cross, nominal=PRODUCTION[mode]
        ratio=float(top)*t*t + float(vector) + float(cross)*t
        return ratio,ratio*float(nominal)
    rq,sq=row("tHq")
    rw,sw=row("tHW")
    rt=t*t
    combined=(sq+sw)/86.6
    return {k:round(v,8) for k,v in {
        "kappa_t":t,"ttH_ratio":rt,"tHq_ratio":rq,"tHW_ratio":rw,
        "tH_sum_fb":sq+sw,"combined_tH_ratio":combined,
        "same_decay_tH_over_ttH_double_ratio":combined/rt,
        "tHq_over_tHW_double_ratio":rq/rw}.items()}


def calibration_branches(r):
    # ATLAS response coefficients in main analysis; normalized to unity at t=1.
    gg_without_fixed_bb=1.01/r-.01
    discriminant=.04**2-4*1.04*(.002-1.002*gg_without_fixed_bb)
    return [(.04+sign*math.sqrt(discriminant))/(2*1.04) for sign in [-1,1]]


def run():
    central=calibration_branches(1.24)
    ranges=list(zip(calibration_branches(.97),calibration_branches(1.56)))
    rows=[predictions(r) for r in [-1,1,*central]]
    for mode,(top,vect,cross,_) in PRODUCTION.items():
        assert top+vect+cross==1
        assert top*vect-(cross/2)**2>0
    details=[]
    top_sum=sum(float(p[0]*p[3]) for p in PRODUCTION.values())
    vec_sum=sum(float(p[1]*p[3]) for p in PRODUCTION.values())
    cross_sum=sum(float(p[2]*p[3]) for p in PRODUCTION.values())
    for root,ends in zip(central,ranges):
        lo,hi=sorted(ends)
        # R_tH/R_ttH = (A+B/t^2+C/t)/86.6; its only nonzero extremum.
        ext=-2*vec_sum/cross_sum
        sample=[lo,hi]+([ext] if lo<ext<hi else [])
        double=[predictions(x)["same_decay_tH_over_ttH_double_ratio"] for x in sample]
        accepted=[max(lo,low) for low,high in INTERVALS if max(lo,low)<min(hi,high)]
        details.append({"kappa_interval_display_scan":[round(lo,8),round(hi,8)],
                        "production_double_ratio_range":[min(double),max(double)],
                        "inside_CMS_1D_profile_at_central":any(a<root<b for a,b in INTERVALS),
                        "inside_earlier_CMS_fixed_kappaV_rounded_intervals_at_central":
                            any(a<=root<=b for a,b in EARLY_FIXED_VECTOR),
                        "scan_overlaps_earlier_CMS_fixed_kappaV":
                            any(max(lo,a)<min(hi,b) for a,b in EARLY_FIXED_VECTOR),
                        "overlap_with_CMS_1D_profile":bool(accepted)})
    assert details[0]["production_double_ratio_range"][0]>details[1]["production_double_ratio_range"][1]
    # Inclusive q/W shape alone is not enough: both production modifiers can be equal.
    alt=(3.58-2.31)/(2.63-2.91)
    assert abs(predictions(alt)["tHq_over_tHW_double_ratio"]-1)<1e-7
    return {"round":3182,"published_CMS_2019_reference_cross_sections_fb":{"tHq":71,"tHW":15.6},
            "CMS_2021_observed_kappa_intervals_profiling_kappaV":INTERVALS,
            "CMS_2019_observed_rounded_kappa_intervals_fixed_positive_kappaV":EARLY_FIXED_VECTOR,
            "CMS_2021_observed_expected_tH_significance_sigma":[1.4,.3],
            "benchmarks_and_two_production_calibration_roots":rows,
            "independent_held_checks":details,
            "extra_kappa_reproducing_unit_tHq_over_tHW_double_ratio":round(alt,8)}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    data=run()
    data=json.loads(json.dumps(data))
    if args.check:
        assert data==json.loads(OUT.read_text(encoding="utf-8"))
        print("3182 independent OK: interference, both mass-response branches and CMS profile")
    else:
        OUT.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")

