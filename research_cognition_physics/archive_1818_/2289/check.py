"""NA14 printed candidate fractions, control sample and two-photon color response."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent


def noncontrol_fraction(lower_signal, upper_control):
    return max(F(0), (lower_signal-upper_control)/(1-upper_control))


def qbounds(table, widths):
    lower = []
    for entry in table.values():
        gamma, sg = entry["gamma"]
        control, sc = entry["pi0"]
        lower.append(noncontrol_fraction(F(gamma-widths*sg,100), F(control+widths*sc,100)))
    return max(lower)


def ratio_box(rows, widths):
    # All numbers are percent of the same observed candidate denominator within one row.
    lows, highs = [], []
    for fitted, sf, predicted, sp in rows:
        lows.append(F(max(0,fitted-widths*sf),predicted+widths*sp))
        if predicted > widths*sp:
            highs.append(F(fitted+widths*sf,predicted-widths*sp))
    return max(lows),min(highs)


def singlet_gain(t, up):
    u2 = (4+2*t*t)/9
    d2 = (1+2*t*t)/9
    base = (1+15*up)/81
    return (up*u2*u2+(1-up)*d2*d2)/base


def max_strength(limit, up):
    # Invert monotone R(t,u) on t>=0, returning the capped physical range t<=1.
    if limit < 1:
        return None
    b = 1+3*up
    t2 = (-b+sqrt(b*b+(limit-1)*(1+15*up)))/2
    return round(min(1.,sqrt(t2)),9)


def strings(values):
    return [str(x) for x in values]


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    table=cfg["table1_FC_pt_above_3_GeV_per_c_percent"]
    f=qbounds(table,0)
    residual = {}
    for name,row in table.items():
        gamma,background=F(row["gamma"][0],100),F(row["pi0"][0],100)
        passing=(gamma-(1-f)*background)/f
        assert 0<=passing<=1 and (1-f)*background+f*passing==gamma
        residual[name]=str(passing)
    assert [qbounds(table,k) for k in range(3)]==[F(17,64),F(2,15),F(0)]
    d=cfg["table2_percent_order_fit_width_predicted_width"]
    high=[row["high"] for row in d.values()]
    all_rows=[r for row in d.values() for r in row.values()]
    gain=F(d["IC"]["high"][0]+d["BC"]["high"][0],d["IC"]["high"][2]+d["BC"]["high"][2])
    forecasts={s:gain*F(d["FC"][s][2],100) for s in ("low","high")}
    assert gain==F(20,21) and forecasts["high"]==F(1,3)
    template=ratio_box(high,1)
    assert template==(F(7,11),F(20,13))
    assert ratio_box(all_rows,1)==(F(7,11),F(7,10))
    equal_weights=F(1,2)
    model=cfg["near_isoscalar_example"]
    reduced=[]
    inclusive=[]
    baseline=[]
    for flavor in ("up","down"):
        charges=model[flavor+"_integer_charges"]
        mean=sum(charges,F(0))/len(charges)
        second=sum(q*q for q in charges)/F(len(charges))
        fourth=sum(q**4 for q in charges)/F(len(charges))
        baseline.append(mean**4)
        reduced.append(second**2)
        inclusive.append(fourth)
    ratio=sum(reduced)/sum(baseline)
    incoherent=sum(inclusive)/sum(baseline)
    assert ratio==singlet_gain(F(1),equal_weights)==F(45,17)
    assert incoherent==F(81,17)
    assert singlet_gain(F(1),F(1))==F(9,4)
    assert singlet_gain(F(1),F(0))==9
    t,st=cfg["FC_high_total_prompt_percent_from_1986_text"]
    b,sb,b0,_=d["FC"]["high"]
    prompt_positive=[]
    for k in (0,1,2):
        correction=(F(t-b-k*(st+sb),100),F(t-b+k*(st+sb),100))
        share=(1-F(b+k*sb,t-k*st),1-F(b-k*sb,t+k*st))
        prompt_positive.append({"widths":k,"nonborn_fraction_of_candidates":strings(correction),
                                "nonborn_fraction_of_prompt":strings(share)})
    total=F(t,100)
    empirical_gain=F(b,b0)
    fixed=ratio*F(b0,100)
    changing=fixed/(1+fixed-F(b0,100))
    return {
        "non_pi0_morphology_sharp_lower_bound_central_one_two_width":strings(qbounds(table,k) for k in range(3)),
        "attaining_residual_component_passing_fractions":residual,
        "held_out_FC_trained_on_IC_BC_high":{"common_factor":str(gain),"predicted_fractions":{k:str(v) for k,v in forecasts.items()},
            "measured_minus_prediction":{k:str(F(d["FC"][k][0],100)-v) for k,v in forecasts.items()}},
        "all_three_high_common_factor_one_two_width":[strings(ratio_box(high,k)) for k in (1,2)],
        "all_six_common_factor_one_width":strings(ratio_box(all_rows,1)),
        "two_photon_gain_equal_u_d":{"singlet_return":str(ratio),"sum_over_colors":str(incoherent)},
        "separate_transfer_factor_for_integer_singlet":{
            "FC_high_central":str(empirical_gain/ratio),"all_high_one_width":strings(x/ratio for x in template),
            "maximum_if_flavor_arbitrary_one_width":str(template[1]/F(9,4)),
            "inclusive_positivity_FC_high_central_maximum":str(total/fixed)},
        "effective_octet_amplitude_upper_for_unit_gain_one_width":{
            "equal_up_down":max_strength(float(template[1]),.5),"arbitrary_flavor":max_strength(float(template[1]),1.)},
        "FC_candidate_denominator_fixed_or_resimulated_with_same_other_yields":strings((fixed,changing)),
        "FC_nonborn_from_inclusive_and_topology":prompt_positive,
        "forecast_FC_Born_if_40percent_corrections_apply_to_accepted_prompt":str(total*(1-F(str(cfg["theory_higher_order_fraction_for_high_pt"])))),
        "charge_asymmetry_gamma_minus_pi0_percentage_points":{k:v[0]-v[2] for k,v in cfg["table3_pt_above_1p7_charged_leader_asymmetry_percent_order_gamma_width_pi0_width"].items()}
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    output=HERE/"results.json"
    if parser.parse_args().check:
        if output.read_bytes()!=raw:
            raise SystemExit("NA14 table audit differs")
    else:
        output.write_bytes(raw)
    print("2289",sha256(raw).hexdigest()[:12])

