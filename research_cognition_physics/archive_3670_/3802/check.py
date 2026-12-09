"""Wang data release: disjoint gate and power holdouts with new interpolation parameters only at training."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import math
import zipfile
import xml.etree.ElementTree as ET
import numpy as np

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def workbook(payload):
    with zipfile.ZipFile(io.BytesIO(payload)) as x:
        strings=["".join(tag.itertext()) for tag in ET.fromstring(x.read("xl/sharedStrings.xml"))]
        root=ET.fromstring(x.read("xl/worksheets/sheet1.xml"))
        rows=[]
        for row in root.findall(".//{*}row"):
            cells={}
            for cell in row:
                column="".join(c for c in cell.get("r") if c.isalpha())
                v=cell.findtext("{*}v")
                if v is not None:
                    cells[column]=strings[int(v)] if cell.get("t")=="s" else float(v)
            if cells:rows.append(cells)
        hdr=rows[0]
        return [{hdr[k]:v for k,v in r.items()} for r in rows[1:]]


def extract(cfg,path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg["zip_sha"]
    with zipfile.ZipFile(path) as z:
        out={}
        for key,name in cfg["tabular_members"].items():
            blob=z.read(name)
            if name.endswith(".xlsx"):
                rows=workbook(blob)
                if key=="rf_double":
                    cols=["send","saw","A","A_dev"]
                elif key.startswith("rf_delta"):
                    cols=["saw","epsilon","epsilon_dev"]
                else:
                    cols=["send","tcw" if key.startswith("bar") else "saw","sigma","x0","A"]
                out[key]=[[r[c] for c in cols] for r in rows]
            else:
                out[key]=np.loadtxt(io.BytesIO(blob),delimiter=",").tolist()
    return out


def router(X,pars,d):
    # The appendix conditional routing rule; use logistic shape normalized to a probability at both tails.
    sa,xa,sb,xb=pars
    def f(y,s,x):
        return 1/(1+np.exp(np.clip((y-x)/s,-650,650)))
    plus=f(X+d,sa,xa)
    minus=f(X-d,sa,xa)
    bp=f(X+d,sb,xb)
    branch=minus*bp/(plus+(minus-plus)*bp)
    return 1-plus*branch-(1-minus)*(1-branch)


def key(v):
    return round(v,8)


def banks(rows):
    result={}
    for send,x,sigma,center,_ in rows:
        result.setdefault(key(x),{})[send]=(sigma,center)
    return {k:(*v["lower"],*v["upper"]) for k,v in result.items() if set(v)=={"lower","upper"}}


def statistics(rows,actual,pred):
    if not rows:return {}
    z=np.array([r[pred]-r[actual] for r in rows])
    return {"n":len(z),"mean_signed":z.mean(),"RMSE":np.sqrt(np.mean(z*z)),"max_abs":max(abs(z))}


def run(cfg,v):
    beta=cfg["coulomb_beta_meV_nm"]
    inter=beta/cfg["model_inter_distance_nm"]
    def onsite(A):
        return 1.5*(np.pi*beta/cfg["saw_period_nm"])**(2/3)*A**(1/3)
    power_anchor=cfg["power_anchor_dBm"]
    threshold=cfg["reference_high_dBm"]
    tolerance=cfg["trial_halfwidth_percentage_points"]
    def shape(P,A):
        return (onsite(A)*10**((P-power_anchor)/60)-inter)/(onsite(A)-inter)
    A0=cfg["rf_confinement_A0_at_28_meV"]
    dA=cfg["rf_confinement_amplitude_uncertainty_meV"]
    xs=np.linspace(*cfg["peak_search_mV"],1601)
    xs2=np.linspace(*cfg["peak_search_mV"],3201)
    def peak(par,d):
        vals=router(xs2,par,d)
        i=vals.argmax()
        assert 0<i<len(xs2)-1
        rough=router(xs,par,d).max()
        assert vals[i]-rough < 2e-5
        return 100*vals[i]
    rfs=banks(v["rf_single"])
    sa={key(P):u for s,P,u,sig in v["rf_double"] if s=="sync"}
    ns={key(P):u for s,P,u,sig in v["rf_double"] if s=="no-sync"}
    dcur={key(P):(d,sd) for P,d,sd in v["rf_delta_curves"]}
    dexc={key(P):(d,sd) for P,d,sd in v["rf_delta_excess"]}
    d28,s28=dcur[power_anchor]
    dr=cfg["electrostatic_detuning_mV"]
    rows=[]
    for P in sorted(set(rfs)&set(sa)&set(ns)&set(dcur)&set(dexc)):
        d=d28*shape(P,A0)
        low=min((d28+s*s28)*shape(P,A0+u*dA) for s in (-1,1) for u in (-1,1))
        high=max((d28+s*s28)*shape(P,A0+u*dA) for s in (-1,1) for u in (-1,1))
        a=100*sa[P]; b=100*ns[P]
        pred=peak(rfs[P],d)
        base=peak(rfs[P],0.)
        rows.append({"P":P,"single_only_async_peak":base,"observed_async_peak":b,
                     "observed_sync_peak":a,"predicted_sync_peak":pred,
                     "predicted_excess":pred-base,"observed_excess":a-b,
                     "d_curves":dcur[P][0],"d_from_excess":dexc[P][0],"pred_d":d,
                     "d_box": [low,high],"curve_sd":dcur[P][1],
                     "d_from_static_anchor":dr*shape(P,A0)})
    regimes={}
    for name,f in [("high_holdout",lambda P:threshold<=P<power_anchor),
                   ("low_holdout",lambda P:P<threshold)]:
        rg=[x for x in rows if f(x["P"])]
        regimes[name]={a:statistics(rg,a,b) for a,b in [("d_curves","pred_d"),
                 ("observed_sync_peak","predicted_sync_peak"),("observed_async_peak","single_only_async_peak"),
                 ("observed_excess","predicted_excess")]}
        regimes[name]["static_anchor_d"]=statistics(rg,"d_curves","d_from_static_anchor")
        regimes[name]["sync_within_trial_tolerance"]=sum(1 for r in rg if abs(r["predicted_sync_peak"]-r["observed_sync_peak"])<=tolerance)
        regimes[name]["excess_within_trial_tolerance"]=sum(1 for r in rg if abs(r["predicted_excess"]-r["observed_excess"])<=tolerance)
        regimes[name]["disjoint_curve_boxes_1sd"]=sum(r["d_curves"]+r["curve_sd"]<r["d_box"][0]
                                                      or r["d_curves"]-r["curve_sd"]>r["d_box"][1] for r in rg)
    bs=banks(v["bar_single"])
    sync={key(r[0]):r[1:] for r in v["bar_sync"]}
    no={key(r[0]):r[1:] for r in v["bar_async"]}
    delta={key(b):(d,sd) for b,d,sd,*_ in v["bar_delta"]}
    b1,b2=cfg["barrier_anchors_V"]
    def bd(B):
        return delta[b1][0]+(B-b1)/(b2-b1)*(delta[b2][0]-delta[b1][0])
    br=[]
    for B in sorted(set(bs)&set(sync)&set(no)):
        y,z=sync[B],no[B]
        d=bd(B)
        # Report unnormalized tabulated probability and conditional versions separately.
        br.append({"B":B,"d":d,"p0":100*router(0.,bs[B],d),"pmax":peak(bs[B],d),
                   "p0_const":100*router(0.,bs[B],dr),"n0":100*router(0.,bs[B],0.),
                   "nmax":peak(bs[B],0.),"observed":y[1],"observed_async":z[1],
                   "conditional_obs":100*y[1]/sum(y[:3]),"sync_missing":100-sum(y[:3]),
                   "sync_tab_error":y[3]})
    internal=[k for k in delta if k not in (b1,b2)]
    assert len(internal)==1
    mid=internal[0]
    nonanchors=[r for r in br if r["B"] not in (b1,b2)]
    inside=[r for r in nonanchors if b1<r["B"]<b2]
    outside=[r for r in nonanchors if r["B"]<b1 or b2<r["B"]]
    mixed=cfg["mixed_counterexample"]
    def additional_shift(volts,dBm):
        return mixed["coefficient_mV_per_V_dBm"]*volts*dBm
    vb=mixed["barrier_offset_V"]
    dp=mixed["power_offset_dBm"]
    return {"snapshots_of_common_control_rows":{"RF":len(rows),"all_RF_curves_fit":len(dcur),
              "RF_peak_model_fit":len(dexc),"barrier":len(br)},"RF_regimes":regimes,
            "RF_results":rows,"barrier_results":br,
            "barrier_holdouts":{p:statistics(nonanchors,a,p) for a,p in [
                   ("observed","p0"),("observed","pmax"),("observed","p0_const"),
                   ("observed_async","n0"),("observed_async","nmax")]},
            "barrier_conditional_outcome":statistics(nonanchors,"conditional_obs","p0"),
            "barrier_within_trial_tolerance":sum(1 for r in nonanchors if abs(r["p0"]-r["observed"])<=tolerance),
            "barrier_inside_train_interval":statistics(inside,"observed","p0"),
            "barrier_outside_train_interval":statistics(outside,"observed","p0"),
            "barrier_conditional_missing_percent_range":[min(r["sync_missing"] for r in br),max(r["sync_missing"] for r in br)],
            "mixed_counterexample_mV":{"on_barrier_axis":additional_shift(vb,0),
                    "on_power_axis":additional_shift(0,dp),"off_axes":additional_shift(vb,dp)},
            "barrier_delta_holdout":{"V":mid,"pred_mV":bd(mid),"observed_mV":delta[mid][0],
                  "reported_width_mV":delta[mid][1],"slope_mV_per_V":(delta[b2][0]-delta[b1][0])/(b2-b1)},
            "energy_context":{"onsite_meV_at28":onsite(A0),"inter_meV":inter,
               "one_RF_anchor_ueV_per_mV":1000*(onsite(A0)-inter)/d28,
               "paper_S6_fit_ueV_per_mV":1000/8.961226306912444,
               "electrostatic_tilt_ueV_per_mV":1000*cfg["electrostatic_tilt_meV"]/dr,
               "blockade_plunger_ueV_per_mV":1000*1.28/22},
            "delta_inference_methods_28":{"curve_mV":d28,"excess_fit_mV":dexc[power_anchor][0],
                                       "single_RF_anchor_width_mV":s28}}


def equal(x,y):
    if isinstance(x,dict):return x.keys()==y.keys() and all(equal(v,y[k]) for k,v in x.items())
    if isinstance(x,list):return len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-8)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--source-zip",type=Path)
    arg=ap.parse_args()
    cfg=read("inputs.json")
    if arg.source_zip:
        data=extract(cfg,arg.source_zip)
        if arg.check:
            assert data==read("source_tables.json")
        else:
            (HERE/"source_tables.json").write_text(json.dumps(data,separators=(",",":"))+"\n",encoding="utf8")
    result=run(cfg,read("source_tables.json"))
    if arg.check:
        assert equal(result,read("results.json"))
        print("3802 acoustic power, gate barrier and cross-axis limits reproduced")
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
