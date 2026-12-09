"""Neutral collective mode of the replicated four-orbital Wilson material; hbar=a=1."""
from pathlib import Path
import argparse
import json
from math import pi, sqrt

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent


def grid(n):
    x, w = leggauss(n)
    x = (x+1)/2
    weights = w[:, None, None]*w[None, :, None]*w[None, None, :]/8
    return x[:, None, None], x[None, :, None], x[None, None, :], weights


def excess_energy2(k, m, t, r):
    v = 2*r*sum(np.sin(a/2)**2 for a in k)
    return t*t*sum(np.sin(a)**2 for a in k) + v*(2*m+v)


def thresholds(n, m, t, r):
    # Divide the positive octant into three pieces according to the largest k.
    u, v, w, weight = grid(n)
    d = excess_energy2((pi*u, pi*u*v, pi*u*w), m, t, r)
    e = np.sqrt(m*m+d)
    measure = weight*3*u*u
    return (float(np.sum(measure*2/e)), float(np.sum(measure*2*e/d)))


def energy_intervals(n, m, t, r):
    # Interval enclosures on each cuboid, including the one at the origin.
    # Bound the positive difference chi(threshold) - chi(0) directly.
    h = pi/n
    l, u = np.arange(n)*h, np.arange(1,n+1)*h
    v_low, v_high = 2*r*np.sin(l/2)**2, 2*r*np.sin(u/2)**2
    s_low = t*t*np.minimum(np.sin(l)**2, np.sin(u)**2)
    s_high = t*t*np.where((l <= pi/2) & (u >= pi/2), 1.,
                           np.maximum(np.sin(l)**2, np.sin(u)**2))

    def delta(v, s):
        shift = v[:, None, None] + v[None, :, None] + v[None, None, :]
        kinetic = s[:, None,None] + s[None,:,None] + s[None,None,:]
        return shift*(2*m+shift) + kinetic

    low, high = delta(v_low, s_low), delta(v_high, s_high)
    elo, ehi = np.sqrt(m*m+low), np.sqrt(m*m+high)
    chi_low = float(np.mean(2/ehi))
    chi_high = float(np.mean(2/elo))
    diff_low = float(np.mean(2*m*m/(ehi*high)))
    low[0,0,0] = np.inf
    diff_high = float(np.mean(2*m*m/(elo*low)))
    diff_high += 2*m*(h/np.sin(h))**2/t**2 * (pi/2*sqrt(3)*h)/pi**3
    return chi_low, chi_high, diff_low, diff_high


def bubble_grid(n, q, m, t, r):
    # Reflection interchanges the two momenta for k_z; symmetric trace is even.
    u, v, w, weight = grid(n)
    x, y, z = pi*u, pi*v, pi*w
    km = (x, y, z-q/2)
    kp = (x, y, z+q/2)
    ea = np.sqrt(m*m+excess_energy2(km,m,t,r))
    eb = np.sqrt(m*m+excess_energy2(kp,m,t,r))
    ma = m + 2*r*sum(np.sin(a/2)**2 for a in km)
    mb = m + 2*r*sum(np.sin(a/2)**2 for a in kp)
    dot = (ma*mb+t*t*sum(np.sin(a)*np.sin(b) for a,b in zip(km,kp))) / (ea*eb)
    pair = ea+eb
    return weight*(1+dot)*2*pair, pair*pair


def locate(weight, pair_squared, u, high):
    def bubble(s):
        return float(np.sum(weight/(pair_squared-s)))
    lo, hi = 0., high
    assert bubble(0.) < 1/u and bubble(hi) > 1/u
    for _ in range(54):
        mid = (lo+hi)/2
        if bubble(mid) > 1/u:
            hi = mid
        else:
            lo = mid
    s = (lo+hi)/2
    omega = sqrt(s)
    inertia = float(np.sum(weight/(pair_squared-s)**2))
    inertia0 = float(np.sum(weight/pair_squared**2))
    pole = 1/(2*omega*u*u*inertia)
    dressed0 = bubble(0.)/(1-u*bubble(0.))
    return {"omega": omega, "inverse_aux_frequency_squared_slope": inertia,
            "aux_one_quantum_weight_times_N": 1/(2*omega*inertia),
            "bilinear_line_weight": pole, "static_pole_share": 2*pole/(omega*dressed0),
            "first_frequency_moment": float(np.sum(weight))/2,
            "static": dressed0, "low_frequency_inertia": inertia0,
            "derivative_expansion_omega": sqrt((1/u-bubble(0.))/inertia0)}


def finite_box(n,m,t,r,u):
    k = np.arange(n)*2*pi/n
    d = excess_energy2((k[:,None,None], k[None,:,None], k[None,None,:]),m,t,r)
    e = np.sqrt(m*m+d)
    pole = locate(8*e/n**3,4*e*e,u,np.nextafter(4*m*m,0.))
    return {"binding": 2*m-pole["omega"], "bilinear_line_weight": pole["bilinear_line_weight"],
            "V_times_delta_s": n**3*(4*m*m-pole["omega"]**2)}


def clean(value):
    if isinstance(value, dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return float(f"{value:.10g}") if isinstance(value,(float,np.floating)) else value


def calc():
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    load = lambda key: json.loads((HERE/data[key]).read_text(encoding="utf-8"))
    m = load("spectrum_inputs")["mass_rest_gap_half"]
    t,r = load("spectrum_results")["calibrated_hopping_and_wilson"]
    target = data["static_susceptibility"]
    output = {"continuum_threshold_q0": 2*m, "integration_orders": {}, "periodic_false_line": {}}
    for n in data["quadrature_orders"]:
        chi0, edge = thresholds(n,m,t,r)
        u = 1/chi0-1/target
        assert 1/edge < u < 1/chi0
        row = {"chi0":chi0, "chi_edge":edge, "U_bind":1/edge,
               "U_critical":1/chi0, "U_calibrated":u, "qz_in_pi":{}}
        for q in data["qz_over_pi"]:
            weights, e2 = bubble_grid(n, q*pi, m,t,r)
            pole = locate(weights,e2,u,4*m*m*(1-1.e-9))
            omega, line = pole["omega"], pole["bilinear_line_weight"]
            other = (pole["first_frequency_moment"]-omega*line)/(2*m)
            pole["finite_window_unwanted_over_pole_upper"] = (other/line)*min(
                1., 4/(data["spectrometer_window"]*(2*m-omega))**2)
            row["qz_in_pi"][str(q)] = pole
        output["integration_orders"][str(n)] = row
    cl,ch,dl,dh = energy_intervals(data["interval_cells_per_octant_axis"],m,t,r)
    assert dl > ch*ch/(target-ch)
    assert (ch+dh) < 1/data["below_threshold_U"]
    output["certified_intervals_rounded_outward_in_report"] = {
        "chi0":[cl,ch], "chi_edge_minus_chi0":[dl,dh],
        "one_over_U_minus_chi0": [cl**2/(target-cl), ch**2/(target-ch)]}
    for n in data["periodic_sides"]:
        output["periodic_false_line"][str(n)] = finite_box(n,m,t,r,data["below_threshold_U"])
    output["infinite_false_line_V_delta_s"] = 8*m/(1/data["below_threshold_U"]-edge)
    slope = load("slope_results")["centered_profiles"]["circle"]["grid"]["64"]
    output["soft_theta_slope_per_flavor_per_mass_unit"] = 2*pi*slope["charge_per_radian_at_zero"]/m
    assert abs(row["qz_in_pi"]["0.0"]["static"]-target)<1.e-7
    return clean(output)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    report=calc()
    file=HERE/"results.json"
    if args.check:
        assert report==json.loads(file.read_text(encoding="utf-8")), "saved values differ"
        print("3271 pole, threshold enclosures and finite-box checks verified")
    else:
        file.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
