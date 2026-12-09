"""Sharp transport minima for unknown pairings and unknown missed outcomes."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def potentials(cost):
    # Values at lower-rail occupation 2,1,0; potential at 1 is fixed to zero.
    pairs = list(itertools.product((-1, 0, 1), repeat=2))
    if cost == "changed_trial":
        pairs = [(a,b) for a,b in pairs if abs(a-b) <= 1]
    elif cost == "gain_lower":
        pairs = [(a,b) for a,b in pairs if a >= 0 >= b]
    elif cost == "loss_lower":
        pairs = [(a,b) for a,b in pairs if a <= 0 <= b]
    return np.array([[a,0,b] for a,b in pairs], dtype=float)


def scores(p, q, f, eta):
    mp, mq = 1-p.sum(), 1-q.sum()
    assert mp >= -1e-8 and mq >= -1e-8
    return f@(p-q) + mp*f.min(axis=1)-mq*f.max(axis=1)-2*eta*np.ptp(f,axis=1)


def lower_envelope_min(l, h):
    # Minimum of the maximum of affine witnesses over one voltage segment.
    slopes=h-l
    left,right=np.triu_indices(len(l),k=1)
    divisor=slopes[left]-slopes[right]
    mask=np.abs(divisor)>1e-14
    points=(l[right[mask]]-l[left[mask]])/divisor[mask]
    points=np.r_[0,1,points[(points>0)&(points<1)]]
    return float(np.min(np.max(l[:,None]+slopes[:,None]*points, axis=0)))


def bounds(p, qs, eta):
    result={}
    for kind in ("changed_trial","moved_electrons","gain_lower","loss_lower"):
        f=potentials(kind)
        v=[scores(p,q,f,eta) for q in qs]
        result[kind]=min(lower_envelope_min(l,h) for l,h in zip(v[:-1],v[1:]))
    return result


def self_test():
    # Independently enumerate integer missed-count completions on a small rational data set.
    p=np.array([3,7,4]); q=np.array([9,0,5])
    denom=16
    filled=lambda a: [ (a+np.array([i,j,denom-a.sum()-i-j]))/denom
                       for i in range(denom-a.sum()+1) for j in range(denom-a.sum()-i+1)]
    vals={k:[] for k in ("changed_trial","moved_electrons","gain_lower","loss_lower")}
    for a,b in itertools.product(filled(p),filled(q)):
        dd=(a-b).cumsum()[:2]
        vals["changed_trial"].append(sum(abs(a-b))/2)
        vals["moved_electrons"].append(sum(abs(dd)))
        vals["gain_lower"].append(sum(np.maximum(dd,0)))
        vals["loss_lower"].append(sum(np.maximum(-dd,0)))
    dual=bounds(p/denom,[q/denom,q/denom],0)
    assert all(abs(min(v)-dual[k])<1e-12 for k,v in vals.items())


def calculate():
    cfg=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    arrays=json.loads((HERE/cfg["source_tables"]).read_text(encoding="utf8"))
    ptable=np.array(arrays[cfg["synchronous"]])
    qtable=np.array(arrays[cfg["delayed"]])
    grid=qtable[:,0]*1000
    rows=[]
    for sample in ptable:
        x=sample[0]*1000
        lo,hi=x+np.array(cfg["relative_offset_mV"])
        if lo<grid[0] or hi>grid[-1]: continue
        knots=np.r_[lo,grid[(grid>lo)&(grid<hi)],hi]
        qs=[np.array([np.interp(t,grid,qtable[:,j])/100 for j in (1,2,3)]) for t in knots]
        p=sample[1:4]/100
        def lower_count_interval(a):
            missing=1-sum(a)
            return [2*a[0]+a[1],2*a[0]+a[1]+2*missing]
        qr=[lower_count_interval(q) for q in qs]
        rows.append({"raw_mV":x, "sync_count_interval":lower_count_interval(p),
                     "delayed_count_interval":[min(v[0] for v in qr),max(v[1] for v in qr)],
                     "bounds":{str(e):bounds(p,qs,e) for e in cfg["per_histogram_extra_tv"]}})
    central=min(rows,key=lambda a:abs(a["raw_mV"]-cfg["nominal_synchronous_zero_raw_mV"]))
    peaks={}
    for e in cfg["per_histogram_extra_tv"]:
        key=str(e)
        peaks[key]={}
        for kind in ("changed_trial","moved_electrons","gain_lower","loss_lower"):
            j=max(range(len(rows)),key=lambda i:rows[i]["bounds"][key][kind])
            peaks[key][kind]={"bound":rows[j]["bounds"][key][kind],"raw_mV":rows[j]["raw_mV"]}
    p_idx=int(np.argmax(ptable[:,2]))
    q_idx=int(np.argmax(100-qtable[:,1]-qtable[:,3]))
    global_gap=(ptable[p_idx,2]-(100-qtable[q_idx,1]-qtable[q_idx,3]))/100
    synchronous_peak=min(rows,key=lambda row:abs(row["raw_mV"]-1000*ptable[p_idx,0]))
    return {"n":len(rows),"synchronous_split_peak":synchronous_peak,
            "all_voltage_mixture":{"synchronous_peak_raw_mV":1000*ptable[p_idx,0],
            "synchronous_split_lower":ptable[p_idx,2]/100,
            "delayed_upper_peak_raw_mV":1000*qtable[q_idx,0],
            "every_delayed_mixture_split_upper":(100-qtable[q_idx,1]-qtable[q_idx,3])/100,
            "lower_bound_on_changed_trial":global_gap,
            "lower_bound_at_extra_tv_each":{str(e):max(0.,global_gap-2*e) for e in cfg["per_histogram_extra_tv"]}},
            "central":central,"maxima":peaks,"rows":rows}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return np.isclose(a,b,atol=1e-10,rtol=1e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    self_test()
    data=calculate()
    path=HERE/"independent_results.json"
    if args.check:
        assert close(data,json.loads(path.read_text(encoding="utf8")))
        print("3805 independent histogram transport and global voltage bounds reproduced")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
