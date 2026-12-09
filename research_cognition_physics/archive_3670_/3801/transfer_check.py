"""Same-barrier delayed-to-synchronous transfer using unlabeled electron number odds."""
import argparse
import json
from pathlib import Path
import numpy as np
from check import HERE,read,matches,tables

def limits(a,b,k):
    central=a[0]/b[0]
    lo=max(0,a[0]-k*a[1])/(b[0]+k*b[1])
    hi=(a[0]+k*a[1])/(b[0]-k*b[1]) if b[0]>k*b[1] else np.inf
    return central,lo,hi

def infer(cfg,data,delta,shift):
    cal=np.array(data["exp_col_dircoup_2e_non-interacting"])
    target=np.array(data["exp_col_dircoup_2e_interacting"])
    x=cal[:,0]*1000
    rows=[]
    def get(v):
        return np.array([np.interp(v,x,cal[:,i]) for i in (1,2,3,4)])
    for record in target:
        v=record[0]*1000+shift
        if min(v-delta,v+delta)<x.min() or max(v-delta,v+delta)>x.max():continue
        p,m=get(v+delta),get(v-delta)
        a,al,au=limits((p[0],p[3]),(p[1],p[3]),1)
        b,bl,bu=limits((m[2],m[3]),(m[1],m[3]),1)
        pred=np.array([a,1,b])/(1+a+b)
        obs=record[1:4]/sum(record[1:4])
        boxes=[(al/(1+al+bu),1-(1+bl)/(1+au+bl)),(1/(1+au+bu),1/(1+al+bl)),(bl/(1+au+bl),1-(1+al)/(1+al+bu))]
        tk=record[1:4];de=record[4]
        low=np.maximum(0,tk-de);up=np.minimum(100,tk+de)
        obs_box=[(l/(l+sum(up)-z),z/(z+sum(low)-l)) for l,z in zip(low,up)]
        mismatch=np.array([max(0,b0-x1,x0-b1) for (b0,b1),(x0,x1) in zip(boxes,obs_box)])
        rows.append({"raw_mV":float(record[0]*1000),"axis_mV":float(record[0]*1000+cfg["published_shifts_mV"]["synchronous"]),
                     "pred":pred.tolist(),"observed":obs.tolist(),"source_box":[list(t) for t in boxes],"target_box":[list(t) for t in obs_box],
                     "box_gaps_points":(100*mismatch).tolist(),"residual_points":(100*(obs-pred)).tolist()})
    def summary(r):
        residual=np.array([row["residual_points"] for row in r])
        gaps=np.array([row["box_gaps_points"] for row in r])
        return {"count":len(r),"rms_points":np.sqrt((residual**2).mean(axis=0)).tolist(),
                "max_absolute_points":abs(residual).max(axis=0).tolist(),"disjoint_boxes_by_channel":(gaps>0).sum(axis=0).tolist(),
                "max_box_gap_points":gaps.max(axis=0).tolist()}
    middle=[r for r in rows if abs(r["axis_mV"])<=cfg["conditional_audit_margin_mV"]]
    return {"all":summary(rows),"central":summary(middle),"nearest_zero":min(rows,key=lambda x:abs(x["axis_mV"])),"rows":rows}

def compute(cfg,data):
    return {name:{str(delta):infer(cfg,data,delta,shift) for delta in (18.1,18.5,18.9)}
            for name,shift in (("raw",0),("published",cfg["published_shifts_mV"]["synchronous"]-cfg["published_shifts_mV"]["delayed"]))}

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--source-zip",type=Path)
    a=ap.parse_args()
    cfg=read("inputs.json")["rails"]
    data=tables(a.source_zip,cfg["raw_fields"]) if a.source_zip else read("source_tables.json")
    result=compute(cfg,data)
    for key in result:
        for delta,item in result[key].items():
            if delta!="18.5":item.pop("rows")
    if a.check:
        assert matches(result,read("transfer_results.json"))
        print("3801 same-barrier conditional probabilities reconstructed from delayed source counts")
    else:
        (HERE/"transfer_results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
