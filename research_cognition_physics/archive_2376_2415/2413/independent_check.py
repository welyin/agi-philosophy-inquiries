"""Independent 2413: conserved source, Rosen screens and finite shear measurements."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def evaluate(kappa=.7, delta=.5, m=4):
    v = np.linspace(0., 1., 16385)
    step = v[1]-v[0]
    weights = np.ones(len(v)); weights[0]=weights[-1]=.5
    def integrate(x):
        return np.dot(x,weights)*step
    omega = 2*math.pi*m
    a = np.cos(kappa*(1-v))
    ap = kappa*np.sin(kappa*(1-v))
    b = delta*(1-np.cos(omega*v))/omega
    bp = delta*np.sin(omega*v)
    bpp = delta*omega*np.cos(omega*v)
    # Independent computation from both physical Jacobi lengths' acceleration.
    h = ap/a
    dxx_over_x = -kappa**2+2*h*bp+bpp+bp**2
    dyy_over_y = -kappa**2-2*h*bp-bpp+bp**2
    ricci = -dxx_over_x-dyy_over_y
    ricci0 = 2*kappa**2*np.ones_like(v)
    theta = 2*h
    thetap = -2*(kappa**2+h*h)
    np.testing.assert_allclose(thetap+theta*theta/2+2*bp**2+ricci,0,rtol=0,atol=1e-13)
    np.testing.assert_allclose(ricci,ricci0-2*bp**2,rtol=0,atol=1e-13)
    assert np.min(ricci)>0 and np.max(np.abs(a*a-(a*np.exp(b))*(a*np.exp(-b))))<8e-16
    nodes = np.arange(0,len(v), (len(v)-1)//m)
    np.testing.assert_allclose(np.r_[b[nodes],bp[nodes]],0,rtol=0,atol=1e-13)
    gap = integrate(ricci0-ricci)
    np.testing.assert_allclose(gap,delta**2,rtol=0,atol=1e-12)
    boost = (1-v)*a*a
    residual = integrate(boost*(ricci0-ricci))
    # Exact integral via sum of cosines: a^2=(1+cos(2*kappa*(1-v)))/2.
    def moment(c):
        if abs(c)<1e-14:
            return .5
        return math.sin(c)/c+(math.cos(c)-1)/c**2
    h0 = 2*omega
    predicted = delta**2/2*(.5+moment(2*kappa)-moment(h0)
                              -(moment(2*kappa+h0)+moment(2*kappa-h0))/2)
    assert abs(residual-predicted)<4e-9
    return {
        "affine_window": [0,1], "kappa_delta_spatial_oscillations": [kappa,delta,m],
        "same_stationary_null_dust_Tuu": round(2*kappa**2,9),
        "minimum_alternative_Ruu": round(float(np.min(ricci)),9),
        "whole_window_Ruu_integral_gap":round(gap,9),
        "area_weighted_boost_integral_gap":round(predicted,9),
        "peak_axis_length_ratio_between_sampled_screens":round(math.exp(2*np.max(b)),9),
        "unlabelled_area_start_and_end":[round(float(a[0]**2),9),1],
        "central_clock_round_trip_time_at_last_screen":round(math.sqrt(2.),9)}


def finite_certificate():
    # Lipschitz shear slope; piecewise means give lower term and sharp error.
    L=1.25
    nodes=np.array([0.,.125,.375,.75,1.])
    b=.5*L*nodes**2
    widths=np.diff(nodes)
    lower=np.sum(np.diff(b)**2/widths)
    cap=L**2*np.sum(widths**3)/12
    exact=L**2/3
    np.testing.assert_allclose(exact,lower+cap,rtol=0,atol=1e-13)
    return {"sampled_affine_times":list(nodes),"assumed_bound_on_abs_b_second":L,
            "squared_shear_integral_lower":round(lower,9),
            "sharp_allowed_error":round(cap,9),"saturating_linear_shear_integral":round(exact,9)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    payload=(json.dumps({"fixed_flux_two_screens":evaluate(),"finite_screen_bound":finite_certificate()},
                        indent=2,allow_nan=False)+"\n").encode()
    file=ROOT/"independent_results.json"
    if args.check:
        if file.read_bytes()!=payload:
            raise SystemExit("independent_results.json differs")
    else:
        with file.open("xb") as f:
            f.write(payload)
    print("2413 independent",hashlib.sha256(payload).hexdigest()[:12])

