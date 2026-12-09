"""Held-out Yb clock isotope shift, with exact finite intervals on primitive data."""
import argparse
import json
from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def endpoints(x, widths, t):
    return product(*[(v-t*e,v+t*e) if e else (v,) for v,e in zip(x,widths)])


def mass_column(ratios):
    # Common, strictly positive denominator cancels from all training weights.
    denom = prod(ratios)
    inv = [denom//x for x in ratios]
    return [a-b for a,b in zip(inv,inv[1:])]


def det_cols(w, a, g, i, j, k):
    return (w[i]*(a[j]*g[k]-a[k]*g[j])
            -w[j]*(a[i]*g[k]-a[k]*g[i])
            +w[k]*(a[i]*g[j]-a[j]*g[i]))


def minors(w, a, g):
    return [-det_cols(w,a,g,1,2,3), det_cols(w,a,g,0,2,3),
            -det_cols(w,a,g,0,1,3), det_cols(w,a,g,0,1,2)]


def raw_neutral_coeff(v):
    return [v[0],v[1],v[2]-v[1],v[3]]


def exact_box(cfg, t):
    f = cfg["neutral_deciHz"]
    ferr = cfg["neutral_widths_deciHz"]
    a_ends = list(endpoints(cfg["alpha_deciHz"],cfg["alpha_widths_deciHz"],t))
    g_ends = list(endpoints(cfg["gamma_deciHz"],cfg["gamma_widths_deciHz"],t))
    low, high = None, None
    dsign = None
    for eta in endpoints(cfg["nuclear_mass_ratios_in_1e_minus12"],cfg["mass_ratio_widths_in_1e_minus12"],t):
        w = mass_column(eta)
        for alpha, gamma in product(a_ends,g_ends):
            v = raw_neutral_coeff(minors(w,alpha,gamma))
            if dsign is None:
                dsign = np.sign(float(v[3]))
            assert v[3]*dsign > 0
            if v[3] < 0:
                v = [-x for x in v]
            center = sum(x*y for x,y in zip(v,f))
            spread = t*sum(abs(x)*e for x,e in zip(v,ferr))
            denom = 10*v[3]
            lo,hi = Fraction(center-spread,denom),Fraction(center+spread,denom)
            if low is None or lo < low:
                low = lo
            if high is None or hi > high:
                high = hi
    return {"factor":t,"residual_range_Hz":[float(low),float(high)],
            "zero_allowed":bool(low <= 0 <= high),"training_determinant_same_sign":True}


def evaluate(cfg):
    raw = cfg["neutral_deciHz"]
    y = [raw[0],raw[1]-raw[2],raw[2],raw[3]]
    alpha,gamma = cfg["alpha_deciHz"],cfg["gamma_deciHz"]
    etas = cfg["nuclear_mass_ratios_in_1e_minus12"]
    w = mass_column(etas)
    v = minors(w,alpha,gamma)
    l = [Fraction(-c,v[3]) for c in v[:3]]
    assert all(sum(weight*item for weight,item in zip(l,col)) == col[-1] for col in (w,alpha,gamma))
    pred = sum(weight*item for weight,item in zip(l,y[:3]))/10
    measured = Fraction(raw[3],10)
    exact = measured - pred
    # Cramer's rule on integer columns, with unit scales restored explicitly.
    det = det_cols(w,alpha,gamma,0,1,2)
    b_mass = Fraction(det_cols(y,alpha,gamma,0,1,2)*prod(etas),det*10*10**12)
    b_alpha = Fraction(det_cols(w,y,gamma,0,1,2),det)
    b_gamma = Fraction(det_cols(w,alpha,y,0,1,2),det)
    wm = [Fraction(x*10**12,prod(etas)) for x in w]
    assert b_mass*wm[3]+b_alpha*Fraction(alpha[3],10)+b_gamma*Fraction(gamma[3],10)==pred
    X = np.array([[float(wm[i]),alpha[i]/10,gamma[i]/10] for i in range(3)])
    scaled = X/np.linalg.norm(X,axis=0)
    sv = np.linalg.svd(scaled,compute_uv=False)
    weights = [-l[0],-l[1],l[1]-l[2],Fraction(1)]
    neutral_worst = sum(abs(t)*e/10 for t,e in zip(weights,cfg["neutral_widths_deciHz"]))
    return {"mass_vector_dimensionless":list(map(float,wm)),
            "singular_values_column_normalized_training_matrix":list(map(float,sv)),
            "training_condition_number":float(sv[0]/sv[-1]),"prediction_leverages":list(map(float,l)),
            "coefficients_b_mass_Hz_b_alpha_b_gamma":list(map(float,[b_mass,b_alpha,b_gamma])),
            "neutral_original_readout_weights_for_residual":list(map(float,weights)),
            "third_line_adjacent_Hz":[x/10 for x in y],
            "neutral_max_contribution_Hz_fixed_X_one_width":float(neutral_worst),
            "min_max_extra_neutral_adjacent_contribution_Hz_fixed_central_X":
               float(abs(exact)/(1+sum(abs(t) for t in l))),
            "heldout_prediction_Hz":float(pred),"heldout_observed_Hz":float(measured),
            "heldout_measured_minus_prediction_Hz":float(exact),
            "exact_rational_residual_Hz":str(exact),
            "boxes":[exact_box(cfg,t) for t in cfg["rectangular_width_multipliers"]]}


def same_results(a,b):
    # SVD last bits can depend on LAPACK; exact rationals and boxes have stable text.
    a,b=dict(a),dict(b)
    for key in ["training_condition_number","singular_values_column_normalized_training_matrix"]:
        assert np.allclose(a.pop(key),b.pop(key),rtol=1e-8,atol=0)
    assert a==b


if __name__=="__main__":
    args=argparse.ArgumentParser()
    mode=args.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    options=args.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    result=evaluate(cfg)
    output=HERE/"results.json"
    if options.write:
        output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        same_results(json.loads(output.read_text(encoding="utf-8")),result)
    print(json.dumps(result,indent=2))
