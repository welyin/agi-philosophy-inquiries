"""Replay published force/thermal responsivities and a distinct same-trial optical test."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent


def rounded(x):
    return round(float(x),10)


def exact(x):
    approx=Fraction(float(x)).limit_denominator(100000)
    np.testing.assert_allclose(x,float(approx),atol=1e-12,rtol=0)
    return str(approx)


def measurement(cfg):
    rows=cfg["rows"]
    ratio=[r["nist"]/r["ptb"] for r in rows]
    # Rounding of the printed Table 1 accounts for small differences with Table 5.
    for r,k in zip(rows,ratio):
        assert abs(100*(k-1)-r["published_DOE_pct"]) < .012
        assert abs(math.hypot(r["nist_U_pct"],r["ptb_U_pct"])-r["published_DOE_U_pct"]) < .020
    anchor=math.exp(sum(math.log(ratio[i]) for i in cfg["scale_anchor_rows"])/2)
    predictions=[]
    for i in cfg["held_out_nist_rows"]:
        pred=rows[i]["ptb"]*anchor
        predictions.append({"nominal_kW":rows[i]["nominal_kW"],
            "prediction_uV_per_W":rounded(pred),"observed_uV_per_W":rows[i]["nist"],
            "relative_residual_pct_obs_over_pred":rounded(100*(rows[i]["nist"]/pred-1))})
    intervals=[]
    for r,x in zip(rows,ratio):
        un,ut=r["nist_U_pct"]/100,r["ptb_U_pct"]/100
        intervals.append((x*(1-un)/(1+ut),x*(1+un)/(1-ut)))
    lower, upper=-math.inf, math.inf
    for j in range(1,len(rows)):
        for i in range(j):
            log_span=math.log(rows[j]["nominal_kW"]/rows[i]["nominal_kW"])
            lower=max(lower,math.log(intervals[j][0]/intervals[i][1])/log_span)
            upper=min(upper,math.log(intervals[j][1]/intervals[i][0])/log_span)
    def common_gain(slope):
        scaled=[(lo/r["nominal_kW"]**slope,hi/r["nominal_kW"]**slope)
                for (lo,hi),r in zip(intervals,rows)]
        return max(p[0] for p in scaled),min(p[1] for p in scaled)
    for alpha in (lower,0.,upper):
        l,u=common_gain(alpha)
        assert l<=u+1e-12
    for alpha in (lower-1e-5,upper+1e-5):
        l,u=common_gain(alpha)
        assert l>u
    return {"relative_responsivities_NIST_over_PTB":list(map(rounded,ratio)),
            "two_low_levels_geometric_scale":rounded(anchor),
            "upper_two_levels":predictions,
            "endpoint_double_ratio":rounded(ratio[-1]/ratio[0]),
            "endpoint_double_ratio_box":list(map(rounded,
                (intervals[-1][0]/intervals[0][1],intervals[-1][1]/intervals[0][0]))),
            "constant_ratio_intersection_box":list(map(rounded,common_gain(0))),
            "nominal_power_exponent_sharp_box":[rounded(lower),rounded(upper)]}


def tagged_source(cfg):
    old=runpy.run_path(str(HERE/cfg["tree_optical_source"]))
    old["material"]()
    initial=old["emitted"]()
    splitter=old["splitter"]()
    fields=[old["shift"](initial,0,np.pi if j==0 else 0) for j in range(3)]
    laws=[np.diag(splitter@field@splitter.T).real.reshape(3,3) for field in fields]
    early,late=np.indices((3,3))
    total=early+late
    for p in laws:
        np.testing.assert_allclose([p[total==n].sum() for n in (0,1,2)],[.25,.5,.25],atol=1e-12)
    out={}
    for name,(w1,w2) in cfg["clock_weights_in_independent_model"].items():
        t=w1*early+w2*late
        mean=[np.sum(p*t) for p in laws]
        conditional_cov=[np.sum(p*t*total)-f*np.sum(p*total) for p,f in zip(laws,mean)]
        d=(mean[1]+mean[2])/2-mean[0]
        np.testing.assert_allclose(conditional_cov,[(w1+w2)/4]*3,atol=1e-12)
        np.testing.assert_allclose(d,(w1-w2)/2,atol=1e-12)
        # A real substitution from an independent, equally prepared complete bank;
        # even if J was revealed and held fixed, its number distribution is the same.
        for p in laws:
            independent=p[:,:,None,None]*laws[0][None,None,:,:]
            stale=np.sum(independent*t[:,:,None,None]*total[None,None,:,:])
            np.testing.assert_allclose(stale,np.sum(p*t)*np.sum(laws[0]*total),atol=1e-12)
        out[name]={"page_contrast":exact(d),"same_trial_covariance":exact(conditional_cov[0]),
                   "replacement_covariance":"0","time_reversed_contrast":exact(-d)}
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    result={"Rogers_2024":measurement(cfg),"separate_tree_source_prediction":tagged_source(cfg)}
    output=(json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode()
    dest=HERE/"results.json"
    if args.check:
        if dest.read_bytes()!=output:
            raise SystemExit("Stored results differ")
    else:
        dest.write_bytes(output)
    print("2034",hashlib.sha256(output).hexdigest()[:12])
