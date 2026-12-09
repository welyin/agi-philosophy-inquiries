"""Position-space harmonicity for the in-phase and quadrature drive coefficients."""
import argparse
import itertools
import json
import runpy
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
OLD=runpy.run_path(str(HERE.parent/"3750"/"check.py"))
PRIMARY="105_fixed_decay"
MEDIAN=OLD["geometric_median"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows_from_grams(data,config):
    models={}
    for step in config["window_intervals"]:
        for kind in ("fixed_decay","linear_baseline","free_complex_pole"):
            vals=[OLD["estimate"](block,config["mode_ringdown_s"],kind)[0] for block in data[str(step)]["on"]]
            models[f"{step}_{kind}"]=np.array(vals)
    return models


def position_data(cfg,source_dir):
    oldcfg=read(HERE.parent/"3750"/"inputs.json")
    keys=[f"{x}/{z}" for x,z,_ in cfg["source_files"]]
    if source_dir:
        oldcfg["files"]=cfg["source_files"]
        grams=OLD["raw_stats"](source_dir,oldcfg)
        return [rows_from_grams(grams[k],oldcfg) for k in keys]
    horizontal=read(HERE/cfg["horizontal_stats"])
    vert=read(HERE/cfg["vertical_complex_blocks"])
    by_pos={}
    for (x,z,_),row in zip(vert["files"],vert["hourly"]):
        by_pos[f"{x}/{z}"]={k:np.array([complex(a,b) for h,a,b in v]) for k,v in row["models"].items()}
    out=[rows_from_grams(horizontal[k],oldcfg) if k in horizontal else by_pos[k] for k in keys]
    assert np.allclose(out[1][PRIMARY],by_pos[keys[1]][PRIMARY],atol=1e-10)
    return out


def parts(z):
    return {"real":z.real,"imag":z.imag,"abs":abs(z),"phase_deg":np.angle(z,deg=True)}


def box(values):
    return {"real":[min(z.real for z in values),max(z.real for z in values)],
            "imag":[min(z.imag for z in values),max(z.imag for z in values)],
            "abs":[min(abs(z) for z in values),max(abs(z) for z in values)]}


def calc(cfg,sets):
    pos=np.array([[float(s.replace(",",".")) for s in row[:2]] for row in cfg["source_files"]])
    a,b=pos[1,0]-pos[0,0],pos[2,0]-pos[1,0]
    h=round(pos[1,1]-pos[3,1],8)
    assert np.isclose(pos[4,1]-pos[1,1],h)
    d=cfg["probe_displacement_cm"]
    x=np.array([2/(a*(a+b)),-2/(a*b),2/(b*(a+b)),0,0])
    z=np.array([0,-2/(h*h),0,1/(h*h),1/(h*h)])
    weights=-d*d*(x+z)
    assert np.isclose(sum(weights),0)
    blocks=[c[PRIMARY] for c in sets]
    vals=np.array([MEDIAN(j) for j in blocks])
    pred=weights@vals
    half_sets=[[MEDIAN(np.array_split(run,2)[h0]) for h0 in (0,1)] for run in blocks]
    halves=[weights@np.array(p) for p in itertools.product(*half_sets)]
    methods=[weights@np.array([MEDIAN(c[key]) for c in sets]) for key in sets[0]]
    spreads=np.array([np.median(abs(vs-m)) for vs,m in zip(blocks,vals)])
    roots=np.array(cfg["measured_horizontal_coordinates_cm"])-pos[1,0]
    poly=np.poly1d(np.poly(roots))
    assert all(abs(poly(r))<1e-9 for r in roots)
    alias=float((poly(1j*d)+poly(-1j*d)-2*poly(0)).real)
    return {"node_order_xz_cm":pos,"node_complex_drive_uV_per_s":[parts(v) for v in vals],
            "node_hourly_median_radial_deviation_uV_per_s":spreads,
            "dxx_uV_per_s_cm2":parts(x@vals),"dzz_uV_per_s_cm2":parts(z@vals),
            "inferred_dyy_uV_per_s_cm2":parts(-(x+z)@vals),
            "symmetric_sum_minus_twice_center_uV_per_s":parts(pred),
            "pair_mean_minus_center_uV_per_s":parts(pred/2),
            "pair_mean_including_center_uV_per_s":parts(vals[1]+pred/2),
            "linear_weights_for_symmetric_sum":weights,
            "identical_bound_on_each_reading_to_sum_factor":np.sum(abs(weights)),
            "if_each_error_is_at_most_its_hourly_deviation_uV_per_s":np.abs(weights)@spreads,
            "same_method_across_positions_nine_models":box(methods),
            "independent_early_late_half_at_five_positions_32_combinations":box(halves),
            "sum_remainder_coefficients_cm3_or_cm4":{
                "max_abs_xxx":d*d*abs(b-a)/3,
                "max_abs_xxxx":d*d*(a*a-a*b+b*b)/12,
                "max_abs_zzzz":d*d*h*h/12,
                "max_abs_yyyy":d**4/12},
            "counterexample_unit_coefficient":{
                "roots_rel_center_cm":roots,"normalized_polynomial_descending":poly.c,
                "true_dyy_at_origin":-float(np.polyder(poly,2)(0)),
                "unmeasured_symmetric_sum_at_d":alias}}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--source-dir",type=Path)
    args=p.parse_args()
    cfg=read(HERE/"transverse_inputs.json")
    result=OLD["rounded"](calc(cfg,position_data(cfg,args.source_dir)),8)
    out=HERE/"transverse_results.json"
    if args.check:
        assert result==read(out)
        print("3751 transverse: OK")
    else:
        out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
