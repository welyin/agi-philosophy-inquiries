"""Paired Earth and Solar source tests. All parameters are dimensionless."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def calculate():
    satellite=json.loads((HERE/"../../archive_2915_2952/2950/inputs.json").read_bytes())["satellite"]
    clocks=json.loads((HERE/"../../archive_3004_3041/3004/inputs.json").read_bytes())["PTB"]
    # Fayet Table II; independent recomposition from its elemental mass values.
    elements={"Ti":(22,47.867),"Al":(13,26.9815),"V":(23,50.9415),
              "Pt":(78,195.084),"Rh":(45,102.9055)}
    def weight(names,fractions):
        return sum(w*elements[n][0]/elements[n][1] for n,w in zip(names,fractions))
    alloys=satellite["physical_alloys"]
    y_ti=weight(["Ti","Al","V"],alloys["Ti_Al_V"])
    y_pt=weight(["Pt","Rh"],alloys["Pt_Rh"])
    delta_y=satellite["delta_B_Z_fayet_table_II"][1]
    assert abs(y_ti-y_pt-delta_y)<1e-5
    me_u=5.48579909e-4
    dq=me_u*delta_y
    eta=satellite["eta_Ti_alloy_minus_Pt_alloy"]*1e-13
    stat,sys=satellite["stat"]*1e-13,satellite["sys"]*1e-13
    amp,amp_width=clocks["E3_over_Cs"]
    du=1.65e-10
    k,kw=amp*1e-18/du,amp_width*1e-18/du
    qe,qs=me_u*.50,me_u*.87
    contrast=k-eta/dq
    corners=[k+i*kw-(eta+j*stat+l*sys)/dq for i,j,l in itertools.product([-1,1],repeat=3)]
    examples={}
    for name,universal in [("neutralize_earth",-.01*qe),("neutralize_sun",-.01*qs)]:
        d=.01
        earth,sun=universal+d*qe,universal+d*qs
        prediction_eta=earth*d*dq
        expected_k=d*sun
        assert math.isclose(expected_k-prediction_eta/dq,d*d*(qs-qe),rel_tol=1e-13)
        examples[name]={"scalar_universal":universal,"electron_relative":d,
                        "satellite_eta":prediction_eta,"solar_k_mu":expected_k,
                        "solar_yb_cs_annual_amplitude":du*expected_k}
    return {"round":3254,"illustrative_source_electron_fractions":{"Earth":.50,"Sun":.87},
        "recomputed_alloy_Z_per_u":[y_ti,y_pt],"published_alloy_difference":delta_y,
        "difference_electron_rest_mass_fraction":dq,
        "earth_clock_k_mu_prediction":{"central":eta/dq,"stat_width":stat/dq,"sys_width":sys/dq},
        "sun_clock_k_mu_from_raw_E3_Cs":{"central":k,"width":kw},
        "positive_contrast_central":contrast,"separate_one_width_corner_range":[min(corners),max(corners)],
        "illustrative_allowed_abs_d_max_using_corners":math.sqrt(max(corners)/(qs-qe)),
        "illustrative_pure_electron_solar_positive_k_max":qs/qe*(eta+stat+sys)/dq,
        "source_neutral_examples":examples}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    path=HERE/"independent_results.json"
    result=calculate()
    if check:
        assert result==json.loads(path.read_bytes())
        print("3254 independent OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
