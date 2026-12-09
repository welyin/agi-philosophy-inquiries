"""Fixed pre-LHCb lattice prediction versus the actual later charge-partner measurement."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def span(vals):
    vals=list(vals)
    return [min(vals),max(vals)]


def box(row,width=1):
    return [row[0]-width*sum(row[1:]),row[0]+width*sum(row[1:])]


def sub(a,b):
    return [a[0]-b[1],a[1]-b[0]]


def overlap_gap(a,b):
    return max(0,a[0]-b[1],b[0]-a[1])


def compute(data):
    light=data["light_2008"]
    octets={}
    for key in ["omega","xi"]:
        scale=light[key+"_table_anchor"]
        tab=light[key+"_scale_central_stat_sys"]
        octets[key]={
            "dimensionless_predictions":{n:row[0]/scale for n,row in zip(light["rows_order"],tab)},
            "Sigma_minus_Lambda_MeV":tab[2][0]-tab[1][0],
            "Sigma_minus_Lambda_1width_interval":sub(box(tab[2]),box(tab[1]))}
    b=data["bmw_2015"]
    total=b["total_central_stat_sys"]
    strong=b["QCD_component_central_stat_sys"]
    em=b["QED_component_central_stat_sys"]
    exp=data["lhcb_2026"]
    anchor=data["lhcb_2017"]["mass_double_plus_central_stat_sys_Lambda_c"]
    single=exp["mass_single_plus_central_stat_sys"]
    reported=exp["difference_single_minus_double_central_stat_sys"]
    lifetime=exp["mass_and_difference_lifetime_shift_MeV"]
    residual=single[0]-(anchor[0]-total[0])
    bounds={}
    for n in [1,2]:
        raw=box(reported,n)
        measured=[-raw[1]-lifetime[1],-raw[0]-lifetime[0]]
        a,b_em=box(strong,n),box(em,n)
        allowed=span((d-aa)/bb for d,aa,bb in itertools.product(measured,a,b_em))
        pred_abs=sub(box(anchor,n),box(total,n))
        exp_abs=box(single,n)
        exp_abs=[exp_abs[0]+lifetime[0],exp_abs[1]+lifetime[1]]
        bounds[n]={"observed_delta_double_minus_single":measured,
                   "full_total_from_lattice":box(total,n),"strong_term_only":a,"em_term_only":b_em,
                   "strong_only_min_gap":overlap_gap(measured,a),"em_only_min_gap":overlap_gap(measured,b_em),
                   "fixed_scheme_weight_interval":allowed,"absolute_single_pred_box":pred_abs,
                   "absolute_single_data_box":exp_abs,"absolute_single_observed_minus_prediction_box":sub(exp_abs,pred_abs)}
    assert abs(total[0]-strong[0]-em[0])<1e-12
    assert overlap_gap(bounds[2]["observed_delta_double_minus_single"],bounds[2]["full_total_from_lattice"])==0
    assert math.isclose(bounds[2]["strong_only_min_gap"],.08,abs_tol=1e-10)
    assert bounds[2]["fixed_scheme_weight_interval"][0]>0 and bounds[2]["fixed_scheme_weight_interval"][1]>1
    assert bounds[2]["observed_delta_double_minus_single"][0]<0
    nominal=-reported[0]
    width_to_admit_strong=(nominal-lifetime[1]-strong[0])/(sum(reported[1:])+sum(strong[1:]))
    width_to_admit_em=(em[0]-nominal+lifetime[0])/(sum(reported[1:])+sum(em[1:]))
    return {"light_sector":octets,
            "double_charm":{"normalized_total_delta_over_Omega":total[0]/b["scale_Omega_MeV"],
            "predicted_single_plus_MeV":anchor[0]-total[0],"observed_minus_predicted_single_MeV":residual,
            "observed_minus_predicted_delta_double_minus_single_MeV":nominal-total[0],
            "central_fixed_scheme_EM_weight":(nominal-strong[0])/em[0],
            "common_reported_width_multiplier_to_admit_strong_only":width_to_admit_strong,
            "common_reported_width_multiplier_to_admit_em_only":width_to_admit_em,
            "older_SELEX_mass_distance_from_same_doublet_prediction_MeV":anchor[0]-total[0]-exp["older_SELEX_single_plus_mass_quoted_in_2026"][0],
            "lifespan_range_fixed_in_all_boxes":exp["lifetime_fs_min_nominal_max"],"input_boxes":bounds}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=json.loads(json.dumps(compute(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))))
    target=HERE/"results.json"
    if args.write:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    elif json.loads(target.read_text(encoding="utf-8"))!=result:
        raise SystemExit("Lattice and collider readouts differ from stored results")
    print("3019: historical holdout, sign convention, common scales, and lifetime envelope verified")
