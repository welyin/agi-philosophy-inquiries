"""Audit the heat-weighing repeat data and an ordinary common-buoyancy explanation."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def run(cfg):
    gas=cfg["argon"]
    p,R=gas["pressure_Pa"],gas["R_J_per_kg_K"]
    Tref=p/(R*gas["rho_ref_kg_m3"])
    rows={}
    for sample in cfg["samples"]:
        dims=sample["dims_mm"]
        geom=1e-9*(math.prod(dims) if sample["shape"]=="block" else math.pi*dims[0]**2*dims[1]/4)
        vol=sample["listed_volume_m3"]
        alpha=sample["alpha_linear_per_K"]
        t1,t2=[t+273.15 for t in sample["temp_C"]]
        m=sample["mass_mg"]*1e-6
        g1,g2=sample["gamma_per_K"]
        err1,err2=sample["printed_width"]
        versions={}
        for key,V in [("table",vol),("dimensions",geom)]:
            # Temperature-dependent part of apparent mass = -A/T; complementary constant drops out.
            A=(p/R)*V*(1-3*alpha*Tref)
            B=A*(1/t1-1/t2)
            diff_box={}
            for n in [0,3]:
                low=max(0.,(g2-g1)-n*(err1+err2))
                high=(g2-g1)+n*(err1+err2)
                assert high>=0
                diff_box[str(n)]=[m*low*t1**2/A,m*high*t2**2/A]
            versions[key]={"buoyancy_shift_ug":B*1e9,"e_required_slope_secant":m*(g2-g1)*(t2-t1)/B,
                           "e_range_any_positive_regression_weights":diff_box}
        rows[sample["label"]]={"geometry_volume_m3":geom,"fractional_volume_difference":geom/vol-1,
            "mass_equivalent_line_changes_ug":[m*g*(t2-t1)*1e9 for g in [g1,g2]],
            "repeat_line_change_ug":m*(g2-g1)*(t2-t1)*1e9,"by_volume_model":versions}
    cu=cfg["samples"][0]; therm=cfg["copper"]
    temperatures=[t+273.15 for t in cu["temp_C"]]
    assert therm["valid_K"][0]<=temperatures[0]<temperatures[1]<=therm["valid_K"][1]
    A,B,C,D,E=therm["Shomate_A_to_E"]
    def molar_kJ(T):
        z=T/1000.
        return A*z+B*z**2/2+C*z**3/3+D*z**4/4-E/z
    deltaH=(molar_kJ(temperatures[1])-molar_kJ(temperatures[0]))*cu["mass_mg"]/therm["M_g_per_mol"]
    work=p*cu["listed_volume_m3"]*3*cu["alpha_linear_per_K"]*(temperatures[1]-temperatures[0])
    shift=(deltaH-work)/cfg["c_m_s"]**2
    copper=rows["Cu"]["by_volume_model"]
    common={}
    for n in [0,3]:
        lows=[]; highs=[]
        for row in rows.values():
            spans=[version["e_range_any_positive_regression_weights"][str(n)] for version in row["by_volume_model"].values()]
            lows.append(min(s[0] for s in spans))
            highs.append(max(s[1] for s in spans))
        common[str(n)]={"largest_lower":max(lows),"smallest_upper":min(highs),"overlap":max(lows)<=min(highs)}
    assert not common["0"]["overlap"] and not common["3"]["overlap"]
    return {"reference_ideal_gas_T_K":Tref,"samples":rows,"common_e_all_three_including_volume_choices":common,
            "copper_energy":{"deltaH_J":deltaH,"p_deltaV_J":work,"deltaU_J":deltaH-work,"delta_mass_pg":shift*1e15,
                        "balance_resolution_over_dU_c2":gas["resolution_ug"]*1e-9/shift,
                        "fractional_temperature_coefficient_per_K":shift/(cu["mass_mg"]*1e-6)/(temperatures[1]-temperatures[0]),
                        "volume_model_buoyancy_difference_ug":copper["dimensions"]["buoyancy_shift_ug"]-copper["table"]["buoyancy_shift_ug"]}}


def matches(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(matches(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(matches(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=2e-11,abs_tol=1e-26)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check",action="store_true")
    action.add_argument("--write",action="store_true")
    parser.add_argument("--source",type=Path)
    args=parser.parse_args()
    cfg=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    if args.source:
        assert hashlib.sha256(args.source.read_bytes()).hexdigest()==cfg["pdf_sha256"]
    result=run(cfg)
    out=HERE/"independent_results.json"
    if args.write:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        assert matches(result,json.loads(out.read_text(encoding="utf8")))
        print("3890 independent OK")
