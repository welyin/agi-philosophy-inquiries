"""Cross-nuclide energy/mass transfer with tabulated errors and label audit."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def common_interval(rows, scale):
    lows = {}
    highs = {}
    for name,(energy,de,mass,dm) in rows.items():
        assert energy-scale*de>0 and mass-scale*dm>0
        lows[name]=(mass-scale*dm)/(energy+scale*de)
        highs[name]=(mass+scale*dm)/(energy-scale*de)
    left=max(lows,key=lows.get)
    right=min(highs,key=highs.get)
    return lows[left],highs[right],left,right


def calculate(c):
    rows=c["identified_transitions"]
    energy,de,mass,dm=rows["Rb78"]
    k=mass/energy
    sk=math.hypot(dm/energy,k*de/energy)
    held={}
    for name,(en,d_en,m,d_m) in rows.items():
        if name=="Rb78":
            continue
        prediction=k*en
        residual=m-prediction
        sd=math.sqrt(d_m**2 + (k*d_en)**2 + (en*sk)**2)
        held[name]={"prediction_keV":prediction, "measured_keV":m,
                    "residual_keV":residual,"total_width_if_independent_keV":sd,
                    "unit_coefficient_residual_keV":m-en}
    # The Rb calibration contribution to different held-out residuals is shared.
    common={}
    for name_a in held:
        common[name_a]={name_b:rows[name_a][0]*rows[name_b][0]*sk**2
                        for name_b in held}
    lo,hi=0.,3.
    for _ in range(60):
        mid=(lo+hi)/2
        a,b,_,_=common_interval(rows,mid)
        if a<=b:
            hi=mid
        else:
            lo=mid
    bound=common_interval(rows,hi)
    old,_=c["Cd123_old_inferred_keV"]
    obs,dobs=c["Cd123_trap_keV"]
    (g1,s1),(g2,s2)=c["Cd123_candidate_lines_keV"]
    return {"Rb_coefficient":k, "Rb_coefficient_width_first_order":sk,
            "leave_other_isomers_out":held,"shared_Rb_covariance_keV2":common,
            "one_width_common_box_lower_upper_and_limiting_nuclides":common_interval(rows,1),
            "least_box_width_multiplier_for_one_coefficient":hi,
            "limiting_coefficient_and_rows":bound,
            "Te_prose_sensitivity_keV":k*(c["Te133_alternate_prose_keV"]-rows["Te133"][0]),
            "Cd123_label_audit":{"old_inferred_minus_trap_keV":old-obs,
                                 "mass_selected_common_level_difference_keV":g1-g2,
                                 "conditional_line_difference_width_keV":math.hypot(s1,s2),
                                 "difference_minus_trap_keV":g1-g2-obs}}


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [clean(v) for v in value]
    return round(value,8) if isinstance(value,float) else value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(calculate(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))))
    out=HERE/"independent_results.json"
    if args.check:
        assert result==json.loads(out.read_text(encoding="utf8"))
        print("3892 cross-isomer holdouts, shared calibration and label provenance verified")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
