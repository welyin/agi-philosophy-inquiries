"""Hold out a cold 87Rb angular mode from hot spectra and compare rotation sources."""
import argparse
from itertools import product
import json
import math
from pathlib import Path


def cold_from_hot(high, low):
    return math.hypot(high, low)/math.sqrt(2)


def inertia(high, low, cold):
    return (high*low/cold**2)**2


def calculate():
    high, low, cold = 338.5, 159.1, 265.6
    width = .8
    predict = cold_from_hot(high, low)
    pred_box = [cold_from_hot(high + sign*width, low + sign*width) for sign in [-1,1]]
    ratios = [inertia(high+i,low+j,cold+k) for i,j,k in product([-width,width],repeat=3)]
    cold_inertia = inertia(high,low,cold)
    low_branch_weight = high**2/(high**2+low**2)
    hidden = {}
    for hz in [5,20]:
        r = hz/cold
        target = 1/cold_inertia
        required = (target-1)/((r**-2-1)-target*(r**2-1))
        test = (1-required+required/r**2)/(1-required+required*r**2)
        assert abs(test*cold_inertia-1) < 1e-10
        # Also preserve absolute static angle response and its f-sum.
        soft = (target-1)/(r**-2-1-(1-r**2)/4)
        hard = soft*(1-r**2)/3
        center = 1-soft-hard
        assert abs(soft*r*r+center+hard*4-1) < 1e-12
        assert abs((soft/r**2+center+hard/4)*cold_inertia-1) < 1e-12
        hidden[str(hz)] = {"two_lines":required, "fixed_static_and_fsum":{
            "low":soft, "central":center,"twice_central":hard}}

    # Caption and description give slightly different bare frequencies. Carry both.
    settings = [[54.,36.],[56.,36.],[34.,51.],[36.,50.]]
    threshold = [{"bare_Hz":[x,y],"sound_ratio_cx_over_cy_for_sign_change":y/x}
                 for x,y in settings]
    return {"hot_scissors_Hz": [high,low], "cold_measured_Hz": cold,
            "each_frequency_quoted_width_Hz": width,
            "trap_frequencies_from_hot_Hz":[(high-low)/2,(high+low)/2],
            "predicted_cold_Hz":predict, "prediction_input_box_Hz":pred_box,
            "cold_readout_minus_prediction_Hz":cold-predict,
            "cold_reduced_inertia_single_line":cold_inertia, "inertia_input_box":[min(ratios),max(ratios)],
            "irrotational_prediction_from_hot":inertia(high,low,predict),
            "hot_lower_line_share_inverse_moment":low_branch_weight,
            "hot_lower_line_share_positive_moment":1-low_branch_weight,
            "angle_step_low_line_weight_to_reach_unit_inertia":hidden,
            "second_material_sign_change_thresholds":threshold,
            "inertia_multiplier_for_5_percent_frequency_excess":1/1.05**2,
            "sources":["https://arxiv.org/pdf/cond-mat/9911195",
                       "https://arxiv.org/pdf/cond-mat/0109193",
                       "https://doi.org/10.1103/PhysRevLett.131.163401"]}


def rounded(value):
    if isinstance(value,dict):
        return {key:rounded(v) for key,v in value.items()}
    if isinstance(value,list):
        return [rounded(v) for v in value]
    return round(value,9) if isinstance(value,float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = rounded(calculate())
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        if result != json.loads(target.read_text(encoding="utf-8")):
            raise SystemExit("3139 independent mismatch")
        print("3139 independent OK")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
