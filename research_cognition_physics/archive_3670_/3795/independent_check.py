"""Revisit holdouts using Perry Table 6. --source TABLE checks selection and numeric transcription."""
import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def extract(path,cfg):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==cfg["source_sha256"]
    src = {}
    found = 0
    eligible = 0
    for line in raw.decode("ascii").splitlines():
        if not line[0:4].strip().isdigit() or "PJ" not in line[5:10]:
            continue
        found += 1
        def num(a,b):
            return float(line[a-1:b]) if line[a-1:b].strip() else None
        key = line[35:42].strip()
        L,M = num(120,128),num(130,138)
        inc = num(159,163)
        angles = (num(154,157),num(236,239))
        if (not key or not L or not M or min(L,M)<=0 or inc is None or inc<=100 or None in angles or
            max(angles)>70 or line[103:106].strip()!="No" or line[115:118].strip()!="No"):
            continue
        eligible += 1
        date = datetime.datetime.strptime(line[11:34].strip(),"%m-%d-%Y %H:%M:%S.%f").isoformat()
        row = dict(id=int(line[:4]),date=date,pj=line[5:10].strip(),orbit=int(line[170:172]),L=L,M=M)
        src.setdefault(key,[]).append(row)
    assert found==2305
    pairs = {}
    for key,rows in sorted(src.items()):
        rows.sort(key=lambda x:(x["date"],x["id"]))
        if rows[0]["orbit"]!=rows[-1]["orbit"]:
            pairs[key]=[rows[0],rows[-1]]
    return {"eligible_rows":eligible,"source_rows":found,"first_last":pairs}


def planck(wavelength_um,temp):
    w=np.array(wavelength_um)*1e-6
    return 1e-6*(2*6.62607015e-34*299792458**2)/(w**5*np.expm1(6.62607015e-34*299792458/(w*1.380649e-23*temp)))


def model(target,cfg):
    centers,widths = np.array(cfg["top_hat_centers_um"]),np.array(cfg["top_hat_widths_um"])
    z,g = np.polynomial.legendre.leggauss(48)
    def bands(t):
        return planck(centers[:,None]+widths[:,None]*z/2,t)@(g/2)
    target = np.array(target)
    case = cfg["mixture_temperature_K"]
    lo,hi = case
    def ratio(t):
        L,M = bands(t)
        return L/M
    color = target[0]/target[1]
    if not ratio(lo)<color<ratio(hi):
        return None
    for _ in range(64):
        mid = (lo+hi)/2
        if ratio(mid)<color:lo=mid
        else:hi=mid
    t = (lo+hi)/2
    area = target[1]/bands(t)[1]
    weights = np.linalg.solve(np.stack([bands(v) for v in case],axis=1),target)
    assert min(weights)>0
    assert max(abs(bands(t)*area/target-1))<1e-10
    l = cfg["monochromatic_holdout_um"]
    # At a known temperature completely identical shortward of 6 microns, different emissivity outside.
    upper = 6.62607015e-34*299792458/(6e-6*1.380649e-23*t)
    points = (z+1)*upper/2
    long_fraction = upper/2*sum(g*points**3/np.expm1(points))/(math.pi**4/15)
    return {"single_T_K":t,"single_area_relative":1.,
            "mixed_areas_over_single":(weights/area).tolist(),
            "bolometric_mixed_over_single":float(weights@(np.array(case,dtype=float)/t)**4/area),
            "outside_band_mixed_over_single":float(weights@planck(l,np.array(case))/(area*planck(l,t))),
            "longer_than_6um_bolometric_fraction":long_fraction,
            "power_ratio_emissivity_0p6_beyond_6um":1-.4*long_fraction}


def summarize(data,cfg):
    pairs = data["first_last"]
    rows={}
    for key,(first,last) in pairs.items():
        predicted = last["M"]*first["L"]/first["M"]
        rows[key]={"first":first["id"],"last":last["id"],"predicted_last_L":predicted,
                   "measured_last_L":last["L"],"factor_actual_over_prediction":last["L"]/predicted}
    factors=np.array([r["factor_actual_over_prediction"] for r in rows.values()])
    out={"sample_size":len(rows),"heldout":rows,
         "median_abs_factor":float(np.median(np.maximum(factors,1/factors))),
         "worst_case_per_input_interval":{}}
    for e in cfg["design_fractional_intervals"]:
        limit=((1+e)/(1-e))**2
        out["worst_case_per_input_interval"][str(e)]={
            "allowed_factor":limit,"inconsistent":int(sum((factors>limit)|(factors<1/limit)))}
    for row in sorted([f for f,_ in pairs.values()],key=lambda x:x["id"]):
        demo=model([row["L"],row["M"]],cfg)
        if demo:
            out["two_physical_temperature_models"]={"source_row":row,**demo}
            break
    return out


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-12)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path)
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    cfg=read("independent_inputs.json")
    compact=HERE/"independent_pairs.json"
    if args.source:
        subset=extract(args.source,cfg)
        if args.check:
            assert subset==read(compact.name)
        else:
            compact.write_text(json.dumps(subset,indent=2)+"\n",encoding="utf8")
    out=summarize(read(compact.name),cfg)
    if args.check:
        assert same(out,read("independent_results.json"))
        print("3795 Io held-out L-band radiances and dual-temperature continuum check verified")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
