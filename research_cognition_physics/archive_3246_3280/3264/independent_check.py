"""Trusted double-Compton polarimetry: gate transfer and its domain of inference."""
import argparse
import itertools
import json
from math import cos, pi, sin, sqrt
from pathlib import Path
import numpy as np


def visibility(ratio):
    return (ratio-1)/(ratio+1)


def peak_ratio(v):
    return (1+v)/(1-v)


def mixture(r, maximum, reference):
    c0, c1 = visibility(reference), visibility(maximum)
    return (visibility(r)-c0)/(c1-c0)


def analysing(theta_deg):
    angle = theta_deg*pi/180
    r = 1/(2-cos(angle))
    return sin(angle)**2/(r+1/r-sin(angle)**2)


def odds(x):
    return x/(1-x)


def traces():
    # Two back-to-back arms referred to the same real linear basis.
    Z, X = np.diag([1,-1]), np.array([[0,1],[1,0]])
    I = np.eye(2)
    ket_plus = np.array([0,1,1j,0])/sqrt(2)
    ket_minus = ket_plus.conj()
    pair = [np.outer(ket,ket.conj()) for ket in (ket_plus,ket_minus)]
    classical = np.diag([0.,.5,.5,0.])
    max_difference = 0
    for th1,th2 in ((60,82),(82,94),(94,100)):
        for phi1,phi2 in itertools.product(np.arange(0,180,15)*pi/180,repeat=2):
            first = I-analysing(th1)*(cos(2*phi1)*Z+sin(2*phi1)*X)
            second = I-analysing(th2)*(cos(2*phi2)*Z+sin(2*phi2)*X)
            weight = np.kron(first,second)
            values = [np.trace(weight@s).real for s in [*pair,classical]]
            max_difference = max(max_difference,max(values)-min(values))
    assert max_difference<1e-12
    Y = np.array([[0,-1j],[1j,0]])
    new_values = [float(np.trace(np.kron(X,Y)@s).real) for s in [*pair,classical]]
    assert np.allclose(sorted(new_values),[-1,0,1])
    return {"tested_linear_ports":3*12*12, "largest_equivalence_residual":max_difference,
            "ideal_X_times_Y_circular_assisted_readout":new_values}


def calculate():
    # 2025 Moskal et al., Science Advances Table 1. Radius is in angular space.
    published = {"82":(2.,.03,2.44,1.54), "94":(1.93,.03,2.15,1.46)}
    windows = {}
    for name,(measured,error,maximum,reference) in published.items():
        corners = [mixture(measured+i*error,maximum+j*.005,reference+k*.005)
                   for i,j,k in itertools.product((-1,1),repeat=3)]
        windows[name] = {"ratios_exp_sigma_max_sim_sep_sim":[measured,error,maximum,reference],
                         "contrast_exp_max_sim_sep_sim":list(map(visibility,[measured,maximum,reference])),
                         "effective_fraction":mixture(measured,maximum,reference),
                         "fraction_box_one_observed_width_and_sim_roundoff":[min(corners),max(corners)]}
    lo,hi=windows["94"]["contrast_exp_max_sim_sep_sim"][2],windows["94"]["contrast_exp_max_sim_sep_sim"][1]
    first,second=[windows[key]["effective_fraction"] for key in ("82","94")]
    pred=lo+(hi-lo)*first
    angle=81.66
    best=analysing(angle)**2
    return {"units":"degrees, otherwise dimensionless","jpet":windows,
            "holdout_94_fixed_accepted_fraction":{"prediction_R":peak_ratio(pred),
                    "R_observation_minus_prediction":1.93-peak_ratio(pred),
                    "contrast_observation_minus_prediction":visibility(1.93)-pred,
                    "relative_acceptance_odds_ratio_needed_for_same_emitted_mixture":odds(second)/odds(first)},
            "geometric_centres_separation_deg":sqrt(2)*12,
            "klein_nishina":{"two_arm_ideal_at_81p66_deg":peak_ratio(best),
                             "two_arm_ideal_point_at_82_deg":peak_ratio(analysing(82.)**2),
                             "two_arm_ideal_point_at_94_deg":peak_ratio(analysing(94.)**2)},
            "CZT_other_experiment":{"theta_box_wide_deg":[70,110],"R_wide":[1.85,.04],
                    "theta_box_narrow_deg":[93,103],"R_narrow":[1.95,.07],
                    "wide_and_narrow_modulation":[visibility(1.85),visibility(1.95)]},
            "missing_polarization_component":traces()}


def clean(value):
    if isinstance(value,dict):
        return {key:clean(v) for key,v in value.items()}
    if isinstance(value,list):
        return [clean(v) for v in value]
    if isinstance(value,(float,np.floating)):
        return 0. if abs(value)<1e-13 else float(f"{value:.12g}")
    return value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(calculate())
    output=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert result==json.loads(output.read_text(encoding="utf-8"))
        print("3264 independent check passed")
    else:
        output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

