"""Finite-stroke electromechanical and phase holdouts on the same charged receiver."""
import argparse
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8-sig"))


def evaluate(d):
    old=load(d["candidate"])
    q=d["q_e"]*d["e_C"]
    cap=d["collector_fF"]*1e-15
    gap=d["nominal_gap_nm"]*1e-9
    x=d["x_nm"]*1e-9
    geom=d["epsilon0_F_m"]*d["moving_area_um2"]*1e-12
    assert math.isclose(old["capacitance_F"],cap) and old["holdout_occupation"]==8
    fixed=cap-geom/gap
    assert fixed>0 and x<gap
    cm,cp = (fixed+geom/(gap-s) for s in (-x,x))
    stroke=2*x
    cf=d["endpoint_C_relative_halfwidth"]
    df=d["differential_capacitance_relative_halfwidth"]
    xf=d["stroke_relative_halfwidth"]
    margin=d["force_difference_aN_halfwidth"]+d["source_residual_aN"]
    def force(n):
        return (n*q)**2*(cp-cm)/(2*stroke*cp*cm)*1e18
    rows=[]
    for n in [0,1,4,6,8]:
        center=force(n)
        low=center*(1-df)/((1+cf)**2*(1+xf))
        high=center*(1+df)/((1-cf)**2*(1-xf))
        uma,upa=((n*q)**2/(2*c) for c in (cm,cp))
        assert math.isclose(center,(uma-upa)/stroke*1e18,rel_tol=5e-12)
        rows.append({"n":n,"work_to_clamp_J":center*1e-18*stroke,
                     "mean_stroke_force_aN":center,"electrical_interval_aN":[low,high],
                     "single_blank_subtracted_interval_aN":[low-margin,high+margin]})
    # Work bit sigma = +/-1 multiplies the coupling to one retained memory.
    # Both subensembles have the same mean capacitive force for an unpolarized bit.
    f=d["hidden_force_aN"]*1e-18
    area=d["h_Js"]/(8*f)
    dwell=area/x
    phase=4*math.pi*f*area/d["h_Js"]
    assert abs(math.cos(phase))<1e-12
    err=d["area_phase_relative_halfwidth"]
    v=d["pair_visibility_certified_lower"]
    eps=d["analyser_abs_error"]
    alt_hi=math.sin(phase*err)
    assert v-eps>alt_hi+eps
    margin_once=2*d["force_difference_aN_halfwidth"]+d["source_residual_aN"]
    held=rows[-1]
    # Distinguish cap force prediction from zero using disjoint measurement intervals
    # for two candidates with identical noise allowance.
    one_sig=held["electrical_interval_aN"][0] - 2*margin
    two_sig=held["electrical_interval_aN"][0] - 2*margin_once
    # +/-1 score; allow half the analysis budget for 3 separate sampling means.
    runs=math.ceil(2*math.log(6/d["risk"])/(eps/2)**2)
    return {"fixed_shunt_fF":fixed*1e15,"end_capacitances_fF":[cm*1e15,cp*1e15],
            "difference_fF":(cp-cm)*1e15,"rows":rows,
            "disjoint_zero_force_margin_aN_under_joint_read":one_sig,
            "disjoint_zero_force_margin_aN_under_two_single_reads":two_sig,
            "required_signed_position_area_m_s":area,"equivalent_dwell_at_x_us":dwell*1e6,
            "visibility_intervals":{"charge_only_lower":v-eps,"hidden_upper":alt_hi+eps},
            "samples_per_setting_half_analysis_budget":runs,"actual_experiment":False}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=evaluate(load("inputs.json"))
    out=ROOT/"results.json"
    if args.check:
        assert json.loads(out.read_text(encoding="utf-8"))==result
        print("physical matched-charge stroke, blank subtraction, signed-area phase checks passed")
    else:
        if out.exists():raise FileExistsError(out)
        out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
