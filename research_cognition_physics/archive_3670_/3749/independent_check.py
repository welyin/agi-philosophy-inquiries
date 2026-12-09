"""Two-nucleus Ramsey transfer, finite correlation time, and a one-bit correction."""
import argparse
import json
from math import atan2, exp, expm1, hypot, pi, sqrt
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss

BASE = Path(__file__).resolve().parent


def kernel(x):
    """Dimensionless integral of an exponential autocovariance."""
    if x < 0.001:
        return x*x*(0.5 + x*(-1/6 + x*(1/24 - x/120)))
    return x + expm1(-x)


def x_ceiling(ratio, gamma_ratio):
    """Solve K(Rx)/K(x)=r^2 for r<R<r^2."""
    assert gamma_ratio < ratio < gamma_ratio**2
    lo, hi = 0.0, 1.0
    while kernel(ratio*hi)/kernel(hi) > gamma_ratio**2:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi)/2
        if kernel(ratio*mid)/kernel(mid) > gamma_ratio**2:
            lo = mid
        else:
            hi = mid
    return (lo + hi)/2


def feedback(phase_variance, rho, flip, nodes):
    """Independently compute both output branches by Gauss-Hermite quadrature."""
    z, weights = hermgauss(nodes)
    first = np.sqrt(2*phase_variance)*z[:,None]
    second = rho*first + np.sqrt(2*phase_variance*(1-rho*rho))*z[None,:]
    distribution = weights[:,None]*weights[None,:]/pi
    raw_moments = []
    for y in (-1, 1):
        probability = (1 + y*(1-2*flip)*np.sin(first))/2
        raw_moments.append(np.sum(distribution*probability*np.exp(1j*second)))
    c = exp(-phase_variance/2)
    c_minus = exp(-phase_variance*(1-rho))
    c_plus = exp(-phase_variance*(1+rho))
    quadrature = (c_minus - c_plus)/2
    corrected = hypot(c,(1-2*flip)*quadrature)
    assert abs(sum(abs(v) for v in raw_moments) - corrected) < 1e-12
    assert abs(sum(raw_moments)-c) < 1e-12
    return {"rho":rho, "bit_flip":flip, "marginal":c, "XX_plus_YY":c_minus,
            "XX_minus_YY":c_plus, "one_bit_corrected_coherence":corrected,
            "feedback_angle_rad":atan2((1-2*flip)*quadrature,c),
            "bell_return":(1+corrected)/2}


def results():
    d=json.loads((BASE/'independent_inputs.json').read_text(encoding='utf8'))
    t, dt=d['phosphorus_e_fold_fit_ms']
    r=d['gamma_MHz_per_T']['P']/d['gamma_MHz_per_T']['Sb']
    observed, dr=d['reported_Sb_over_P']
    x=x_ceiling(observed+2*dr,r)
    design=d['feedback_design']
    return {
        "gamma_ratio":r,"quasistatic_Sb_from_P_ms":[r*(t-dt),r*t,r*(t+dt)],
        "reported_ratio":observed,"residual_in_reported_ratio_halfwidths":(r-observed)/dr,
        "fast_limit_time_ratio":r*r,"OU_two_halfwidth_x_ceiling":x,
        "OU_tau_min_ms_with_two_halfwidth_box":(t-2*dt)/x,
        "bell_return_without_feedback":(1+exp(-design['single_nucleus_phase_variance_rad2']/2))/2,
        "paired_design":[feedback(design['single_nucleus_phase_variance_rad2'],rho,flip,
                                  design['quadrature_nodes'])
                         for rho in design['correlations'] for flip in design['symmetric_bit_error_examples']]
    }


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    actual=results()
    output=BASE/'independent_results.json'
    if args.check:
        expected=json.loads(output.read_text(encoding='utf8'))
        def rounded(data):
            if isinstance(data,dict):
                return {k:rounded(v) for k,v in data.items()}
            if isinstance(data,list):
                return [rounded(v) for v in data]
            return round(data,10) if isinstance(data,float) else data
        assert rounded(expected)==rounded(actual)
        print('3749 independent two-species coherence and one-bit feedback verified')
    else:
        output.write_text(json.dumps(actual,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
