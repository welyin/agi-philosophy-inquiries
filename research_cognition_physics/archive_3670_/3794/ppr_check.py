"""Native I31 sky, night-side brightness and the strong local-uniformity hypothesis."""
import argparse
from pathlib import Path
import json
import hashlib
import numpy as np
import xml.etree.ElementTree as XML
from check import HERE,compute,read,similar

def columns(path):
    return {node.findtext("{*}name"):slice(int(node.findtext("{*}field_location"))-1,int(node.findtext("{*}field_location"))-1+int(node.findtext("{*}field_length"))) for node in XML.parse(path).findall(".//{*}Field_Character")}

def obtain(source,cfg):
    for n,h in cfg["sha256"].items():
        assert hashlib.sha256((source/n).read_bytes()).hexdigest()==h
    a=(source/"GLOBAL01.TAB").read_text().splitlines()
    b=(source/"geometry_GLOBAL01.GEO").read_text().splitlines()[3:]
    assert len(a)==len(b)==12426
    idx=columns(source/"GLOBAL01.xml")
    jdx=columns(source/"geometry_GLOBAL01.xml")
    target=[];dark=[]
    for u,v in zip(a,b):
        get=lambda k:float(u[idx[k]])
        geo=lambda k:float(v[jdx[k]])
        key=v[jdx["ADJUSTED_SCLK"]].strip().split("/")
        assert int(key[0])==int(get("ADJUSTED_RIM")) and float(key[1])==get("ADJUSTED_MOD91")
        if get("FILTER_POSITION")!=cfg["field_filter"] or get("BOOM_CORRUPTED_FLAG")!=0: continue
        if geo("DLIMB")>=cfg["sky_limb_min_deg"]:
            dark.append(get("RADIOMETRY_DATA_NUMBER"))
        if geo("DLIMB")<=0 and abs(geo("LAT"))<=cfg["near_equator_max_lat_deg"] and cfg["min_night_inc_deg"]<=geo("INC")<=180 and 0<=geo("EMI")<=cfg["limb_emission_max_deg"]:
            target.append([geo("LAT"),geo("LON"),get("BRIGHTNESS_TEMPERATURE")])
    cells={}
    for lat,lon,t in target:
        k=f"{int(np.floor((lat+90)/cfg['grid_deg']))},{int(np.floor(lon/cfg['grid_deg']))}"
        cells.setdefault(k,[]).append(t)
    return {"native_rows":len(a),"night_by_grid_K":{k:sorted(v) for k,v in sorted(cells.items())},
            "sky_count":len(dark),"sky_DN_quantiles_05_50_95":np.quantile(dark,[.05,.5,.95]).tolist()}

def audit(cfg,values):
    forecast=compute(read("inputs.json"))["orbital"]["Lainey"]
    q=forecast["surface_W_m2"]+forecast["width_W_m2"]
    upper=(cfg["passive_equator_T_K"]**4+q/cfg["sigma_SB"])**.25
    cells=list(values["night_by_grid_K"].values())
    temp=np.concatenate(cells)
    return {"conditional_gray_uniform_upper_K":upper,"night_samples":len(temp),"occupied_bins":len(cells),
            "night_K_quantiles_10_50_90_99_100":np.quantile(temp,[.1,.5,.9,.99,1]).tolist(),
            "threshold_audit":{str(d):{"samples":int(sum(temp>upper+d)),
                                      "bins_with_any":sum(max(v)>upper+d for v in cells),
                                      "bins_with_median":sum(float(np.median(v))>upper+d for v in cells)}
                               for d in cfg["offset_tests_K"]},
            "offlimb_sky_count":values["sky_count"],"sky_DN_quantiles_05_50_95":values["sky_DN_quantiles_05_50_95"]}

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--source-dir",type=Path)
    args=ap.parse_args()
    cfg=read("ppr_inputs.json")
    if args.source_dir:
        vals=obtain(args.source_dir,cfg)
        if args.check:assert similar(vals,read("ppr_features.json"))
        else:(HERE/"ppr_features.json").write_text(json.dumps(vals,indent=2)+"\n",encoding="utf8")
    else:vals=read("ppr_features.json")
    out=audit(cfg,vals)
    if args.check:
        assert similar(out,read("ppr_results.json"))
        print("3794 matched NASA PDS clocks, sky and conditional nightside brightness checked")
    else:(HERE/"ppr_results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
