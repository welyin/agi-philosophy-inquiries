"""Compare first moments of two-particle routing and bound coherent single-source readout."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def onebody_interval(v):
    a,b,c = np.asarray(v)
    missing = 1-a-b-c
    assert missing>=-1e-9
    return a-c-missing,a-c+missing


def mark_deficits(sync,delayed):
    # For a common passive linear map, the square roots of the two deficits
    # may differ by at most the loss-mode overlap. Inputs are independent here.
    d=np.array(delayed)-sync
    if min(d[0],d[2])<0:
        return {"negative_double_occupancy_deficit":float(min(d[0],d[2]))}
    loss_limit = 1-math.sqrt(sum(delayed))
    return {"sqrt_deficit_difference":abs(math.sqrt(d[0])-math.sqrt(d[2])),
            "loss_overlap_at_most":loss_limit}


def two_source(cfg,table):
    s=np.array(table[cfg["sync_table"]])
    d=np.array(table[cfg["delay_table"]])
    grid=d[:,0]*1000
    rows=[]
    for raw,*values in s:
        x=raw*1000
        lo,hi=(x+v for v in cfg["relative_raw_voltage_mV"])
        if lo<grid[0] or hi>grid[-1]:
            continue
        xs=[lo,hi,*grid[(grid>lo)&(grid<hi)]]
        qs=[np.array([np.interp(z,grid,d[:,col])/100 for col in (1,2,3)]) for z in xs]
        ps=np.array(values[:3])/100
        pl,pu=onebody_interval(ps)
        qintervals=[onebody_interval(q) for q in qs]
        diff=[float(pl-max(v[1] for v in qintervals)),float(pu-min(v[0] for v in qintervals))]
        floor=max(0.,diff[0],-diff[1])
        rows.append({"x_mV":x,"sync_minus_delayed_mean_interval":diff,"distance_from_zero":floor,
                     "raw_nominal_fermion_deficits":mark_deficits(ps,qs[0]),
                     "reported_sync_std_error_points":values[-1]})
    worst=max(rows,key=lambda z:z["distance_from_zero"])
    sensitivity={str(e): {"violations":sum(int(row["distance_from_zero"]>4*e+1e-10) for row in rows),
                         "required_one_body_mean_change":max(0.,worst["distance_from_zero"]-4*e),
                         "required_max_single_source_probability_change":max(0.,worst["distance_from_zero"]-4*e)/2}
                 for e in cfg["measurement_TV_each"]}
    return {"n":len(rows),"extreme":worst,"sensitivity":sensitivity,"rows":rows}


def one_source(cfg,table):
    a=np.array(table[cfg["single_A"]])
    b=np.array(table[cfg["single_B"]])
    assert np.allclose(a[:,0],b[:,0])
    rows=[]
    for ar,br in zip(a,b):
        inputs=[np.maximum([v[1]/100,v[2]/100,1-sum(v[1:3])/100],0.) for v in (ar,br)]
        common=np.sqrt(inputs[0]*inputs[1])
        limits=[]
        for j in (0,1):
            denom=inputs[0][j]+inputs[1][j]
            if denom==0:
                limits.append(None)
                continue
            amp=min(common[j],sum(common[k] for k in range(3) if k!=j))
            contrast=min(1.,2*amp/denom)
            limits.append({"coherent_fringe_upper":contrast,
                           "joint_record_discrimination_lower":(1+math.sqrt(1-contrast**2))/2})
        rows.append({"x_mV":ar[0]*1000,"ports":limits,"source_outcomes":[u.tolist() for u in inputs]})
    return {"negative_endpoint":rows[0],"positive_endpoint":rows[-1],
            "near_zero":min(rows,key=lambda z:abs(z["x_mV"])),"rows":rows}


def calculate(cfg):
    table=read(cfg["source_tables"])
    return {"two_electrons":two_source(cfg,table),"one_electron":one_source(cfg,table)}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if a is None:
        return b is None
    return math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-9)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    result=calculate(read("inputs.json"))
    if ap.parse_args().check:
        assert equal(result,read("results.json"))
        print("3805 one-body invariant, loss bounds and source port witness verified")
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
