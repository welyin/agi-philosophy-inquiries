"""Endpoint visibility comparison for the published strontium spin experiment."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def strengths(freq_mhz, anchor, endpoints, exponent):
    return freq_mhz * (anchor / np.asarray(endpoints))**exponent


def visibility(freq_mhz, t, alpha):
    return np.asarray(alpha)*np.sin(8*np.pi*t*np.asarray(freq_mhz)*1e-3)


def log_binomial_coeff(n):
    denominator=math.lgamma(n+1)
    return np.array([denominator-math.lgamma(k+1)-math.lgamma(n-k+1) for k in range(n+1)])


def binomial_dist(log_coeff,p):
    n=len(log_coeff)-1
    k=np.arange(n+1)
    logs=log_coeff + k*math.log(p) + (n-k)*math.log1p(-p)
    probs=np.exp(logs-max(logs))
    return probs/probs.sum()


class ProjectiveCounts:
    def __init__(self,near,far):
        self.n=near
        self.f=far
        self.coeff=[log_binomial_coeff(near),log_binomial_coeff(far)]
        self.k=np.arange(near//2+1,near+1, dtype=np.int64)

    def ratio_cdf(self,means,r):
        # Integer floor avoids ambiguity on a ratio equal to the printed threshold.
        ratio=Fraction(str(r))
        a,b=ratio.numerator,ratio.denominator
        far_max=(b*self.n*self.f + a*self.f*(2*self.k-self.n))//(2*b*self.n)
        pm1,pm2=[binomial_dist(c,(1+m)/2) for c,m in zip(self.coeff,means)]
        far_dist=np.r_[0,np.cumsum(pm2)]
        good_near=pm1[self.k]
        assert good_near.sum()>.999
        return float(good_near @ far_dist[np.clip(far_max+1,0,self.f+1)] / good_near.sum())


def bisect(fun,lo,hi):
    lv,hv=fun(lo),fun(hi)
    assert lv*hv<0,(lv,hv)
    for _ in range(48):
        mid=(lo+hi)/2
        if fun(mid)*lv>0:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def calculate(cfg):
    d=np.array(cfg["endpoints_um"])
    alpha=np.array(cfg["detector_factors"])
    d0=cfg["calibration_d_um"]
    center,err=cfg["calibration_mHz"]
    t=cfg["hold_time_s"]
    counts=ProjectiveCounts(*cfg["shots"])
    ratio=round(1-cfg["reported_decline_percent"]/100,6)
    half=cfg["reporting_resolution_percent"]/200
    cut=[round(ratio+delta,6) for delta in (-half,0,half)]

    def means(exponent,freq=center,anchor=d0):
        return visibility(strengths(freq,anchor,d,exponent),t,alpha)

    def vratio(exponent,freq=center,anchor=d0):
        m=means(exponent,freq,anchor)
        return float(m[1]/m[0])

    rows={}
    for power in cfg["power_models"]:
        rows[str(power)]={
            "endpoint_frequencies_mHz":strengths(center,d0,d,power).tolist(),
            "endpoint_parity_expectations":means(power).tolist(),
            "ratio_far_over_near":vratio(power),
            "P_ratio_at_most_rounded_low_center_high":[counts.ratio_cdf(means(power),r) for r in cut],
            "P_ratio_at_most_high_at_calibration_minus_plus_error":[
                counts.ratio_cdf(means(power,freq),cut[2]) for freq in (center-err,center+err)],
        }
    geom=(d[0]/d[1])**3
    min_ratio=alpha[1]/alpha[0]*geom
    assert min_ratio<rows["3"]["ratio_far_over_near"]
    # Invert the binned ratio statistic in the restricted 0..8 first-lobe power family.
    n_low=bisect(lambda n:counts.ratio_cdf(means(n),cut[2])-.025,0,8)
    n_high=bisect(lambda n:counts.ratio_cdf(means(n),cut[0])-.975,0,8)
    n_eff=bisect(lambda n:vratio(n)-ratio,0,8)
    sample=np.linspace(0,8,33)
    assert min(np.diff([counts.ratio_cdf(means(n),ratio) for n in sample]))>=-1e-12
    # Calibration in Hz is inferred from the published d labels using the Methods relation.
    si=cfg["SI"]
    ion_mass=cfg["mass_number"]*si["atomic_mass_kg"]
    predicted_traps=(np.sqrt(2*si["coulomb_constant_N_m2_C2"]*si["e_C"]**2/
                              (ion_mass*(np.r_[d[0],d0,d[1]]*1e-6)**3))/(2*np.pi))
    return {"fits_and_predictions":rows,"printed_ratio_range":cut,
            "geometry":{
                "predicted_trap_freqs_from_distance_labels_MHz":(predicted_traps/1e6).tolist(),
                "squared_trap_frequency_far_over_near":geom,
                "trap_frequency_far_over_near":math.sqrt(geom),
            },
            "amplitude_free_positive_first_lobe_ratio_lower":min_ratio,
            "ratio_using_2p41um_anchor":vratio(3,anchor=cfg["alternative_label_d_um"]),
            "central_power_estimate_from_endpoint_ratio_only":n_eff,
            "rounded_ratio_central_calibration_equal_tail_95_candidate_n": [n_low,n_high],
            "constant_interaction_would_need_alpha_far_at_fixed_alpha_near":ratio*alpha[0],
            "lower_ratio_tail_assumes":"independent signed binary shots with calibrated contrasts fixed",
            "calibration_check_same_distance_expected_visibility":float(visibility(center,t,.75)),
            "future_same_trap_field_rotation_signed_parity":{
                "aligned":float(visibility(center,t,.75)),
                "magic_angle_degrees":math.degrees(math.acos(1/math.sqrt(3))),
                "magic_angle_secular_prediction":0,
                "perpendicular":float(visibility(-.5*center,t,.75)),
                "axis_independent_control_any_angle":float(visibility(center,t,.75)),
            },
            }


def compare(a,b):
    if isinstance(b,dict):
        assert a.keys()==b.keys()
        for k in b: compare(a[k],b[k])
    elif isinstance(b,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    elif isinstance(b,(float,int)):
        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-20),(a,b)
    else: assert a==b


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--check",action="store_true")
    opt=args.parse_args()
    stamp=HERE/"results.json"
    out=calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    if opt.check:
        compare(out,json.loads(stamp.read_text(encoding="utf8")))
        print("3831 main checks passed")
    else:
        stamp.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
