"""Thermal orientation on a polyhedral cap, cross-checked with direct angle transfers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def cap(par, h):
    n, r = par["faces"], par["radius"]
    a = r * np.sin(np.pi / n)
    u = r*r + h*h
    side = np.sqrt(u-a*a)
    alpha = 2*np.arcsin(a / np.sqrt(u))
    return 2*np.pi-n*alpha, 2*n*a*h/(u*side), n*a*side, alpha


def fourier(par, h, t, weight):
    n, j = par["faces"], par["coupling"]
    # I_l(j/T) and its first x derivative from the actually isolated bond.
    angles = 2*np.pi*np.arange(128)/128
    c = np.cos(angles)
    log_weights = (j/t)*c
    lifted = np.exp(log_weights)
    coeff = np.fft.rfft(lifted).real[:23] / 128
    deriv = np.fft.rfft(lifted*c).real[:23] / 128
    ell = np.arange(coeff.size)
    phase, slope, area, _ = cap(par, h)
    degeneracy = np.where(ell == 0, 1., 2.)
    arg = weight*ell*phase
    fourier_terms = degeneracy * coeff**n
    z = np.cos(arg) @ fourier_terms
    u = -n*j*np.sum(degeneracy*coeff**(n-1)*deriv*np.cos(arg))/z
    force = -t*slope*np.sum(fourier_terms*(weight*ell)*np.sin(arg))/z
    s = np.log(z)+u/t
    return z, u, s, force, area


def direct(par, h, t, m):
    n, j = par["faces"], par["coupling"]
    _, _, _, alpha = cap(par, h)
    q = 48
    a = 2*np.pi*np.arange(q)/q
    # Explicitly enumerate a periodic ring using positive transfer matrices.
    delta = a[None, :] - a[:, None] - m*alpha
    mat = np.exp(j*np.cos(delta)/t)/q
    return np.trace(np.linalg.matrix_power(mat,n))


def integrate(func, lo, hi):
    x,w = np.polynomial.legendre.leggauss(32)
    return (hi-lo)/2 * sum(wi*func((lo+hi)/2+(hi-lo)*xi/2) for xi,wi in zip(x,w))


def rnd(x):
    return round(float(x),9)


def run(par):
    n,r,t,j = par["faces"],par["radius"],par["temperature"],par["coupling"]
    a = r*np.sin(np.pi/n)
    h0 = np.sqrt((a/np.sin(3*np.pi/(4*n)))**2-r*r)
    np.testing.assert_allclose(cap(par,h0)[0],np.pi/2)
    h1,h2 = [h0+v for v in par["stroke_offsets"]]
    half, spring = par["half_window"],par["spring"]
    rows=[]
    for m in par["m_values"]:
        eps = 1.e-5
        for h in [0.,h1,h0,h2]:
            z,u,s,f,_ = fourier(par,h,t,m)
            np.testing.assert_allclose(z,direct(par,h,t,m),rtol=3e-13)
            work = t*(np.log(direct(par,h+eps,t,m))-np.log(direct(par,h-eps,t,m)))/(2*eps)
            np.testing.assert_allclose(work,f,rtol=3e-8,atol=3e-9)
        left,right = fourier(par,h1,t,m),fourier(par,h2,t,m)
        heat = t*(right[2]-left[2])
        def force_temp(x):
            return (fourier(par,x,t+eps,m)[3]-fourier(par,x,t-eps,m)[3])/(2*eps)
        np.testing.assert_allclose(heat,t*integrate(force_temp,h1,h2),rtol=1e-7,atol=1e-9)
        np.testing.assert_allclose(heat, right[1]-left[1]+integrate(lambda x:fourier(par,x,t,m)[3],h1,h2),atol=1e-10)
        def density(x):
            return np.exp(-spring*(x-h0)**2/(2*t))*fourier(par,x,t,m)[0]
        low = integrate(density,h0-half,h0)
        high = integrate(density,h0,h0+half)
        norm=low+high
        mean_area=integrate(lambda x:cap(par,x)[2]*density(x),h0-half,h0+half)/norm
        mean_phi=integrate(lambda x:cap(par,x)[0]*density(x),h0-half,h0+half)/norm
        rows.append({"order_weight":m,"load_at_quarter_turn":rnd(fourier(par,h0,t,m)[3]),
                     "heat_for_same_isothermal_stroke":rnd(heat),
                     "probability_released_height_above_mark":rnd(high/norm),
                     "mean_area":rnd(mean_area),"mean_integrated_curvature":rnd(mean_phi)})
    assert rows[0]["load_at_quarter_turn"] < -0.1
    assert rows[1]["load_at_quarter_turn"] == 0
    assert abs(rows[0]["probability_released_height_above_mark"]-rows[1]["probability_released_height_above_mark"]) > 0.005
    np.testing.assert_allclose(fourier(par,0,t,1)[0],fourier(par,0,t,2)[0])
    return {"checks":"PASS","height_at_pi_over_two":rnd(h0),"area_at_pi_over_two":rnd(cap(par,h0)[2]),
            "shape_histogram_semantics":"true closed-ring Gibbs, bare spring and hard stops",
            "rows":rows}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    blob=(json.dumps(run(json.loads((BASE/"inputs.json").read_text(encoding="utf-8"))),indent=2)+"\n").encode()
    output=BASE/"results.json"
    if args.check:
        assert blob==output.read_bytes()
    else:
        with output.open("xb") as stream:
            stream.write(blob)
    print("2764 verified",hashlib.sha256(blob).hexdigest()[:12])
