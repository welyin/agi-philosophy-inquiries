"""Withhold the late BEST source calorimetry epochs. No detector rates enter the fit."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
CR = 27.703
DT = 0.006  # Twice the half-life uncertainty used by the calorimeter paper, days.
# Rows 1--10, corrected JINST 16 E06001 Table 2: day, Acalc, Acal, Aheat (MCi).
TABLE = [
 (10.4125, 2.624,.020, 2.6284,.0134, 2.6279,.0085),
 (20.5563, 2.037,.015, 2.0404,.0114, 2.0381,.0058),
 (30.4292, 1.591,.010, 1.5952,.0080, 1.5938,.0039),
 (40.3847, 1.233,.007, 1.2442,.0097, 1.2419,.0029),
 (50.4583, .962,.007, .9667,.0072, .9652,.0023),
 (60.3771, .751,.004, .7539,.0077, .7532,.0017),
 (70.4139, .584,.003, .5863,.0070, .5857,.0013),
 (80.4049, .455,.003, .4557,.0081, .4556,.0010),
 (90.4139, .354,.0032, .3546,.0096, .3559,.0008),
 (100.3972,.276,.002, .2758,.0065, .2770,.0006),
]


def decay(t, half):
    return 2**(-t/half)


def fit_early(rows):
    # Weights define an estimator only; no independent Gaussian errors are assumed.
    denominator = sum((decay(day, CR)/width)**2 for day, _, width in rows[:5])
    return sum(decay(day, CR)*value/width**2 for day, value, width in rows[:5])/denominator


def screen(rows, extra_epoch_fraction=0.):
    dates = [day-rows[0][0] for day, _, _ in rows]
    d = [decay(t, CR) for t in dates]
    # Bring any true T in [CR-DT,CR+DT] into a conservative nominal-T box.
    lo = [(val*(1-extra_epoch_fraction)-2*err)*decay(t, CR)/decay(t, CR+DT)
          for t,(_,val,err) in zip(dates,rows)]
    hi = [(val*(1+extra_epoch_fraction)+2*err)*decay(t, CR)/decay(t, CR-DT)
          for t,(_,val,err) in zip(dates,rows)]
    def interval(half):
        change = [decay(t, half)-x for t,x in zip(dates,d)]
        lower, upper = 0.,1.
        # For a common positive strength, every lower/shape <= every upper/shape.
        for i in range(len(rows)):
            for j in range(len(rows)):
                coefficient = lo[i]*change[j]-hi[j]*change[i]
                right = hi[j]*d[i]-lo[i]*d[j]
                if coefficient>0:
                    upper = min(upper,right/coefficient)
                elif coefficient<0:
                    lower = max(lower,right/coefficient)
                else:
                    assert right>=0
        assert lower<=upper
        return [lower,upper]
    max_constant = interval(math.inf)[1]
    # Fraction 20% at the first measurement: pair each later epoch with epoch 1.
    # This condition is necessary; all ten pairwise conditions can tighten it.
    f = .20
    lower, upper = 0.,math.inf
    for j in range(1, len(rows)):
        l = (lo[j]/hi[0]-(1-f)*d[j])/f
        u = (hi[j]/lo[0]-(1-f)*d[j])/f
        if l>0:
            lower=max(lower,-dates[j]/math.log2(l))
        if u<1:
            upper=min(upper,-dates[j]/math.log2(u))
    assert lower<CR<upper
    assert interval(CR)==[0.,1.]
    return {"constant_fraction_upper_at_first_epoch":max_constant,
            "fraction20_necessary_half_life_days_from_epoch1_pairs":[lower,upper],
            "allowed_fraction_if_same_half_life":interval(CR)}


def calculate():
    results = {}
    for name,col in [("enthalpy",1),("calibration_curve",3),("two_point",5)]:
        rows=[(r[0],r[col],r[col+1]) for r in TABLE]
        A0=fit_early(rows)
        pred=[A0*decay(t,CR) for t,_,_ in rows[5:]]
        observations=[v for _,v,_ in rows[5:]]
        residual=[v/p-1 for v,p in zip(observations,pred)]
        # The 1-width intersections only test compatibility, not a joint coverage level.
        def reference_intersection(block):
            return [max((v-u)/decay(t,CR) for t,v,u in block),
                    min((v+u)/decay(t,CR) for t,v,u in block)]
        first=reference_intersection(rows[:5])
        last=reference_intersection(rows[5:])
        assert first[0]<=first[1] and last[0]<=last[1]
        assert max(first[0],last[0])<=min(first[1],last[1])
        results[name]={"early_fitted_A0_MCi":A0,"predicted_late_MCi":pred,
            "observed_late_MCi":observations,"late_observed_over_prediction_minus_one":residual,
            "max_absolute_late_fractional_residual":max(map(abs,residual)),
            "early_reference_onewidth_intersection":first,"late_reference_onewidth_intersection":last,
            **screen(rows),"with_extra_one_percent_each_epoch":screen(rows,.01)}
    power = 217.856*3.414
    return {"half_life_days_used":CR,"methods_share_measurements":True,"three_reductions":results,
            "initial_source_thermal_power_W":power,"scale_example_20_percent_initial_power_W":.2*power,
            "Ge_capture_free_lifetime_inner_outer_days":[30.97,31.55],
            "Ge_minus_calorimeter_lifetimes_in_individual_Ge_widths":[(30.97-27.710)/3.90,(31.55-27.710)/2.89],
            "PRC_listed_impurities_two_width_upper_W":.0047,
            "initial_twenty_percent_over_PRC_listed_impurity_upper":.2*power/.0047}


def tidy(x):
    if isinstance(x,dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list):
        return [tidy(v) for v in x]
    if isinstance(x,float):
        return round(x,10) or 0.
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=tidy(calculate())
    wire=(json.dumps(result,indent=2)+"\n").encode()
    if args.check:
        assert json.loads((HERE/"independent_results.json").read_bytes())==result
    else:
        (HERE/"independent_results.json").write_bytes(wire)
    print("1997 independent",hashlib.sha256(wire).hexdigest()[:12])
