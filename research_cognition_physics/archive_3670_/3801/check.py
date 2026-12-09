"""Two separately calibrated electron devices: published timings and measured routing tables."""
import argparse
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def read(p):
    return json.loads((HERE/p).read_text(encoding="utf8"))

def tables(archive,names):
    if hashlib.sha256(archive.read_bytes()).hexdigest()!="67c4c33822ad1c0045f6ba43eb2bd90e6d2761288f43a0bb126816a727fa3f66":
        raise ValueError("Different Wang et al. v1 deposit")
    with zipfile.ZipFile(archive) as z:
        return {Path(n).stem:np.loadtxt(io.BytesIO(z.read(n)),delimiter=",").tolist() for n in names}

def timing(cfg):
    t,dt=cfg["source_ps"]
    s,ds=cfg["two_source_fitted_ps"]
    g,dg=cfg["fitted_visibility"]
    hb=658.2119569 # microelectronvolt ps
    energy=hb/t*math.sqrt(1/g-1)
    con=lambda unc: [unc[0]*math.log(2),unc[1]*math.log(2)]
    return {"source_half_widths_ps":con([t,dt]),"collision_half_widths_ps":con([s,ds]),
            "center_shift_equivalent_flight_time_ps":cfg["fitted_zero_ps"],
            "half_cycle_ps":500/cfg["frequency_GHz"],
            "pure_equal_emitters":1.,
            "minimum_lifetime_mismatch_visibility_in_reported_box":4*(t-dt)*(t+dt)/(2*t)**2,
            "energy_offset_rival_ueV":energy,"dephasing_rival_time_ps":2*t*g/(1-g),
            "compensating_energy_scan_ueV":[-energy,0,energy],
            "energy_offset_rival_visibility":[1.,g,1/(1+4*(1/g-1))],
            "dephasing_rival_visibility":[g/(1+g*g*(1/g-1)),g,g/(1+g*g*(1/g-1))],
            "boxed_energy_offset_ueV":[hb/(t+dt)*math.sqrt(1/(g+dg)-1),hb/(t-dt)*math.sqrt(1/(g-dg)-1)]}

def readout(z):
    """Conditional distribution among the two recognized source exits."""
    return z[0]/sum(z[:2])

def logit(p):
    return math.log(p)-math.log1p(-p)

def rail_results(cfg,data):
    single=[np.array(data[key]) for key in ("exp_dir_coupl_1el_bot","exp_dir_coupl_1el_top")]
    pair=[np.array(data["exp_col_dircoup_2e_"+name]) for name in ("non-interacting","interacting")]
    delay=np.array(data["exp_collision_delay"])
    sx=single[0][:,0]*1e3
    assert np.allclose(sx,single[1][:,0]*1e3) and all(np.allclose(sx,table[:,0]*1e3) for table in pair)
    delta=cfg["model_delta_mV"]; off=cfg["published_shifts_mV"]
    def interp(table,x):
        return [np.interp(x,sx,table[:,col])/100 for col in (1,2,3)]
    def conditional_at(table,x):
        return readout(interp(table,x))
    def interval(table,x,mult):
        l,u,err=interp(table,x)
        # Monotone in each coordinate; both normalized probabilities may vary.
        low_l,low_u=max(0,l-mult*err),max(0,u-mult*err)
        high_l,high_u=min(1,l+mult*err),min(1,u+mult*err)
        return low_l/(low_l+high_u),high_l/(high_l+low_u)
    def residual_summary(rows):
        residual=np.array(rows)*100
        return {"rows":len(rows),"mean_error_points":residual.mean(axis=0).tolist(),
                "rms_points":np.sqrt((residual**2).mean(axis=0)).tolist(),"max_abs_points":np.abs(residual).max(axis=0).tolist()}
    results={}
    for convention in ("same_raw_voltage","published_offsets"):
        outcome={}
        for ti,label in enumerate(("delayed","synchronous")):
            residual=[];cal_rows=[]; conditional_rows=[]; model_residual=[]; widths=[]
            for row in pair[ti]:
                xv=row[0]*1000
                axis=xv+off[label]
                x=xv if convention=="same_raw_voltage" else axis-off["single"]
                if x<sx[0]-1e-9 or x>sx[-1]+1e-9:continue
                a,b=[interp(v,x) for v in single]
                forecast=np.array([a[0]*b[0],a[0]*b[1]+a[1]*b[0],a[1]*b[1]])
                observed=row[1:4]/100
                residual.append(observed-forecast)
                cal_rows.append({"raw_mV":xv,"axis_mV":axis,"predicted":forecast.tolist(),"observed":observed.tolist(),
                                 "std_column":float(row[4]/100)})
                if label!="synchronous" or abs(axis)>cfg["conditional_audit_margin_mV"]:continue
                logs=np.array([[logit(conditional_at(v,x+delta)),logit(conditional_at(v,x-delta))] for v in single])
                interactions=logs[:,0]-logs[:,1]
                discrepancy=interactions[0]-interactions[1]
                limits={}
                for k in cfg["marginal_halfwidths"]:
                    jj=[]
                    for table in single:
                        a0,a1=interval(table,x+delta,k)
                        b0,b1=interval(table,x-delta,k)
                        # If reported widths reach an endpoint, retain the infinite log-odds range.
                        ll=lambda p: -math.inf if p<=0 else math.inf if p>=1 else logit(p)
                        jj.append([ll(a0)-ll(b1),ll(a1)-ll(b0)])
                    diff=[jj[0][0]-jj[1][1],jj[0][1]-jj[1][0]]
                    limits[str(k)]=[None if not math.isfinite(v) else v for v in diff]
                J=interactions.mean()
                h1,h2=logs.mean(axis=1)-J/2
                logits=np.array([h1+h2+J,h1,h2,0.])
                weights=np.exp(logits-max(logits));weights/=weights.sum()
                model=np.array([weights[0],weights[1]+weights[2],weights[3]])
                q=observed/observed.sum()
                model_residual.append(q-model)
                widths.append(discrepancy)
                conditional_rows.append({"axis_mV":axis,"cross_log_odds_mismatch":discrepancy,
                    "mismatch_box":limits,"conditional_joint_forecast":model.tolist(),
                    "recognized_pair_observed":q.tolist(),"difference_points":(100*(q-model)).tolist()})
            outcome[label]={"product_forecasts":cal_rows,"product_summary":residual_summary(residual)}
            if conditional_rows:
                outcome[label]["conditional_joint"]=conditional_rows
                outcome[label]["symmetric_joint_summary"]=residual_summary(model_residual)
                outcome[label]["necessary_condition_mismatches"]={str(k):sum(
                    (v[0] is not None and v[0]>0) or (v[1] is not None and v[1]<0)
                    for item in conditional_rows for v in [item["mismatch_box"][str(k)]]) for k in cfg["marginal_halfwidths"]}
        results[convention]=outcome
    separate=delay[delay[:,0]!=0]
    same=delay[delay[:,0]==0][0]
    results["balanced_delay"]={"one_period_ps":1000/cfg["period_frequency_GHz"],
        "remote_means":(separate[:,1:4].mean(axis=0)/100).tolist(),"remote_minmax_p11_percent":[min(separate[:,2]),max(separate[:,2])],
        "synchronous":(same[1:4]/100).tolist(),"registered_missing_synchronous":1-same[1:4].sum()/100,
        "change_in_split_points":same[2]-np.mean(separate[:,2])}
    return results

def compute(cfg,data):
    return {"timing":timing(cfg["timing"]),"rails":rail_results(cfg["rails"],data)}

def matches(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    if a is None or b is None:return a==b
    return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-8)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--source-zip",type=Path)
    args=ap.parse_args()
    cfg=read("inputs.json")
    if args.source_zip:
        data=tables(args.source_zip,cfg["rails"]["raw_fields"])
        if args.check:assert data==read("source_tables.json")
        else:(HERE/"source_tables.json").write_text(json.dumps(data,separators=(",",":"))+"\n",encoding="utf8")
    else:data=read("source_tables.json")
    result=compute(cfg,data)
    if args.check:
        assert matches(result,read("results.json"))
        print("3801 two source lifetimes, separate and synchronous partitions, conditional joint odds checked")
    else:(HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
