"""Cross-delay odds and sharp total-variation distance from a common same-rail tilt."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def normalized(data):
    return data / np.sum(data)


def conditional_same_range(row, confusion):
    a,b,c = row
    missing = 1-(a+b+c)
    assert missing >= -1e-10 and 1-b>0
    return max(0.,(a-confusion)/(1-b)), min(1.,(a+missing+confusion)/(1-b))


def tv_floor(p, low_r, high_r, confusion):
    a,b,c = p
    missing = 1-(a+b+c)
    return max(0., (1-high_r)*a-high_r*(c+missing)-confusion,
               low_r*c-(1-low_r)*(a+missing)-confusion)


def calculate(cfg):
    tables=read(cfg["tables"])
    delay=np.array(tables[cfg["delay_key"]])
    q0=normalized(delay[delay[:,0]!=0,1:4].mean(axis=0))
    p0=normalized(delay[delay[:,0]==0,1:4][0])
    odds=lambda data:(data[0]+data[2])/data[1]
    weight=odds(p0)/odds(q0)
    qtable=np.array(tables[cfg["delayed_trace"]])
    ptable=np.array(tables[cfg["synchronous_trace"]])
    grid=qtable[:,0]*1000
    rows=[]
    for entry in ptable:
        axis=entry[0]*1000
        p=entry[1:4]/100
        qlo,qhi=(axis+offset for offset in cfg["delayed_minus_synchronous_raw_lookup_mV"])
        if qlo<grid[0] or qhi>grid[-1]:
            continue
        knots=[qlo,qhi,*grid[(grid>qlo)&(grid<qhi)]]
        qrows=np.array([[np.interp(x,grid,qtable[:,col])/100 for col in (1,2,3)] for x in knots])
        qc=normalized(qrows[1])
        pred=normalized(qc*np.array([weight,1,weight]))
        # The synchronous table can have unregistered events; bound all category assignments.
        def best_floor(confusion):
            ranges=[conditional_same_range(q,confusion) for q in qrows]
            return tv_floor(p,min(x[0] for x in ranges),max(x[1] for x in ranges),confusion)

        floors={str(confusion):best_floor(confusion) for confusion in cfg["contamination"]}
        lo, hi = 0., 1.
        for _ in range(45):
            mid=(lo+hi)/2
            if best_floor(mid)>0.:
                lo=mid
            else:
                hi=mid
        rows.append({"axis_raw_mV":axis,"predicted_if_uniform":pred.tolist(),
                     "observed_recognized":normalized(p).tolist(),"uniform_tilt_TV_floor":floors,"minimum_extra_confusion_sensitivity":hi})
    dif=np.array([np.array(v["predicted_if_uniform"])-v["observed_recognized"] for v in rows])
    summary={}
    for delta in cfg["contamination"]:
        key=str(delta)
        vals=[v["uniform_tilt_TV_floor"][key] for v in rows]
        imax=int(np.argmax(vals))
        summary[key]={"max_TV_floor":max(vals),"axis_at_max_mV":rows[imax]["axis_raw_mV"],
                      "positive_floors":sum(bool(v>1e-10) for v in vals)}
    return {"conditional_weight":weight,"apparent_U_over_kBT":-math.log(weight),
            "n_transfers":len(rows),"per_category_forecast_RMS":np.sqrt(np.mean(dif*dif,axis=0)).tolist(),
            "max_required_extra_confusion":max(v["minimum_extra_confusion_sensitivity"] for v in rows),
            "robust_lower_bounds":summary,"held_out_settings":rows}


def agrees(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(agrees(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(agrees(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=calculate(read("thermal_inputs.json"))
    if parser.parse_args().check:
        assert agrees(data,read("thermal_results.json"))
        print("3802 common thermal occupancy tilt, registered losses and voltage uncertainty reproduced")
    else:
        (HERE/"thermal_results.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
