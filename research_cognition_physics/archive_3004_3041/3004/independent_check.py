"""PTB optical ratio to two Dy isotope lines, preserving perihelion phase."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def comparison(train, measured, optical_k, dy_hz):
    centre, width = train
    obs, obs_width = measured
    alpha = centre / optical_k
    err = width / abs(optical_k)
    pred = alpha * dy_hz
    pred_width = dy_hz * err
    residual = obs - pred
    independent_width = math.hypot(obs_width, pred_width)
    return {"train": train, "annual_or_drift_alpha": [alpha,err], "predicted_dy_signed_half_difference":
            [pred,pred_width], "held_out_dy_signed_fit": measured, "residual": residual,
            "residual_width_assuming_independence": independent_width,
            "residual_standardized_assuming_independence": residual/independent_width,
            "residual_two_reported_widths_box": [residual-2*(obs_width+pred_width),residual+2*(obs_width+pred_width)]}


def calculate():
    k=-6.95
    rf_hz=2e15
    year=comparison([-16e-18,13e-18],[.18,.17],k,rf_hz)
    trend=comparison([-6.8e-18,7.5e-18],[-.12,.14],k,rf_hz)
    a,sa=year["annual_or_drift_alpha"]
    potential=1.65e-10
    mu162,mu164=234.7e6,753.5e6
    diff=(mu162-mu164)/2
    mean=(mu162+mu164)/2
    # One balanced hypothetical design; the raw isotope fit weights are not given.
    beta=year["residual"]/diff
    offset=-.17-mean*beta
    nu162=rf_hz*a+mu162*beta+offset
    nu164=-rf_hz*a+mu164*beta+offset
    assert abs((nu162-nu164)/2-.18)<1e-13 and abs((nu162+nu164)/2+.17)<1e-13
    tabulated=(8.5e6*mu162-(-2.6e6)*mu164)/2
    return {"source": {"training":"https://arxiv.org/pdf/2010.06620",
                       "holdout":"https://arxiv.org/pdf/1304.6940"},
            "PTB_Kalpha_E3_over_E2":k, "annual_positive_at_perihelion":year,
            "secular_per_year_same_record_secondary_not_added":trend,
            "dy_separate_same_sign_nuisance_fits_same_data":{"annual_Hz":[-.17,.17],
                                                                "linear_Hz_per_year":[.41,.14]},
            "rounded_Dy_table_I_half_difference_sensitivity_Hz":tabulated,
            "annual_dy_pred_using_rounded_table_I_Hz":a*tabulated,
            "PTB_k_alpha_positive_potential":[a/potential,sa/potential],
            "Dy_signed_potential_k_reconstructed_from_positive_half_difference":[-.18/(rf_hz*potential),.17/(rf_hz*potential)],
            "balanced_design_nuisance_counterexample_not_reconstruction":{"residual_fractional_common_Dy_vs_reference":beta,
                   "common_additive_Hz_for_two_Dy_isotopes":offset,"isotope_Hz_162_164":[nu162,nu164]},
            "conditional_seasonal_fractional_reference_ceiling_for_0p01Hz_half_difference":.01/abs(diff)}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,abs_tol=1e-29,rel_tol=3e-13)


if __name__=="__main__":
    cli=argparse.ArgumentParser(__doc__)
    flag=cli.add_mutually_exclusive_group()
    flag.add_argument("--check",action="store_true")
    flag.add_argument("--write",action="store_true")
    args=cli.parse_args()
    results=calculate()
    target=HERE/"independent_results.json"
    if args.write:
        target.write_text(json.dumps(results,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    elif not same(results,json.loads(target.read_text(encoding="utf-8"))):
        raise SystemExit("3004 independent Dy predictions differ from saved data")
    else:
        print("3004 independent Dy phase, measured holdouts and common modes verified")
