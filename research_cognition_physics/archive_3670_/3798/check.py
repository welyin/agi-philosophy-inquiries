"""Heralded exchange symmetry and interval force witness, with the same temperature and clamp."""
import argparse
import itertools
import json
import math
from pathlib import Path
HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def outward_candidates(x0,xmix,frac,weight):
    return [a + (b-a)*v/q for a,b,q,v in itertools.product(x0,xmix,frac,weight)]


def interval(vals):
    return [min(vals),max(vals)]


def force_result(row,cfg):
    meter=cfg["force_halfwidth_aN"]
    f=cfg["splitter_probability_center"]
    df=cfg["splitter_probability_halfwidth"]
    q=[f-df,f+df]
    bare=row["antisymmetric_orbital"][2]
    mixed=row["source_mix"][2]
    tagged=row["symmetric_orbital"][2]
    assert math.isclose(bare+(mixed-bare)/f,tagged,abs_tol=1e-12)
    x0=[bare-meter,bare+meter]
    xm=[mixed-meter,mixed+meter]
    xh=[tagged-meter,tagged+meter]
    sep=interval(outward_candidates(x0,xm,q,[0,.5]))
    ideal=interval(outward_candidates(x0,xm,q,[1.]))
    wrong=cfg["wrong_tag_design_fraction"]
    cont=interval(outward_candidates(x0,xm,q,[1-wrong,1]))
    # The smallest distance between real-force intervals; can be zero.
    lo=max(0.,sep[0]-xh[1],xh[0]-sep[1])
    blind=max(0.,sep[0]-cont[1]-2*meter,cont[0]-sep[1]-2*meter)
    inferred=None
    if xm[1]<x0[0] or xm[0]>x0[1]:
        fractions=[u*(c-a)/(b-a) for a,b,c,u in itertools.product(x0,xm,xh,q)]
        inferred=[max(0.,min(fractions)),min(1.,max(fractions))]
    return {"calibration_zero_mix":[bare,mixed],"nominal_heralded":tagged,
            "all_separable_source_forces":sep,"heralded_from_references":ideal,
            "heralded_with_wrong_tags":cont,"inferred_exchange_fraction_from_three_reads":inferred,
            "measured_center_box_clearance_to_separable_aN":lo,
            "robust_design_clearance_including_two_meter_halfwidths_aN":blind}


def compute(d):
    material=read(d["material"])
    settings=[d["primary_setting"],*d["holdouts"]]
    rows={k:force_result(material["rows"][d["reference_onsite"]+","+k],d) for k in settings}
    f=d["splitter_probability_center"]
    p=(f-d["splitter_probability_halfwidth"])/2
    target=d["desired_heralded_starts"]
    log=math.log(1/d["confidence_failure"])
    # For binomial K, P(K<target) <= exp[-(Np-target)^2/(2Np)].
    n=math.ceil((target+log+math.sqrt(log*log+2*target*log))/p)
    return {"settings":rows,"nominal_first_split_probability":1-f,
            "nominal_double_split_herald_probability":f/2,"success_lower_design":p,
            "minimum_initial_pairs_sufficient_by_chernoff":n,
            "chernoff_failure_upper":math.exp(-(n*p-target)**2/(2*n*p))}


def agrees(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(agrees(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(agrees(x,y) for x,y in zip(a,b))
    if a is None:return b is None
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    result=compute(read("inputs.json"))
    path=HERE/"results.json"
    if ap.parse_args().check:
        assert agrees(result,read(path))
        print("3798 two-filter source, finite-reference force witness and starting-pair cost reproduced")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
