"""Coupled Einstein-scalar propagation and a held-out scalar-curvature covariance."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def point_equations(omega, f):
    # A generalized Brinkmann metric has only H in g_uu; a conformal
    # positive-frequency mode supplies a nontrivial four-dimensional solution.
    kap, px, py = 1.21, 0.77, -0.42
    slope = math.sqrt(2*f)*omega

    def mode(point):
        u, v, x, y = point
        phase = omega * (u-0.78)
        X = math.cos(phase)
        U = math.tan(phase)/omega
        log_derivative = -omega * math.tan(phase)
        V = v-log_derivative*(x*x+y*y)/2
        angle = -kap*V + (px*x+py*y)/X - (px*px+py*py)*U/(2*kap)
        return np.exp(1j*angle)/X

    def field(point):
        return mode(point).real

    def metric(point):
        return (-2*slope/f * mode(point)/(-1j*kap)).real

    d = 0.00017
    steps = np.eye(4)*d

    def first(fun, p, i):
        return (fun(p+steps[i])-fun(p-steps[i]))/(2*d)

    def second(fun, p, i, j):
        if i == j:
            return (fun(p+steps[i])-2*fun(p)+fun(p-steps[i]))/(d*d)
        return (fun(p+steps[i]+steps[j])-fun(p+steps[i]-steps[j])
                -fun(p-steps[i]+steps[j])+fun(p-steps[i]-steps[j]))/(4*d*d)

    max_wave = max_einstein = max_trace = 0
    nonlinear_terms = []
    for p in np.array([[0.48, -0.17, 0.29, -0.38],
                       [0.73, 0.11, -0.22, 0.42],
                       [1.09, -0.27, 0.15, 0.33]]):
        h0 = -omega**2 * (p[2]**2+p[3]**2)
        dphi = np.array([first(field, p, i) for i in range(4)])
        wave = (-2*second(field, p, 0, 1)-h0*second(field, p, 1, 1)
                +second(field, p, 2, 2)+second(field, p, 3, 3))
        target = np.outer([slope, 0, 0, 0], dphi)/f
        target = target + target.T
        hhvv = second(metric, p, 1, 1)
        ricci = np.zeros((4, 4))
        ricci[0, 1] = ricci[1, 0] = -hhvv/2
        for i in (2, 3):
            ricci[0, i] = ricci[i, 0] = -second(metric, p, 1, i)/2
        ricci[0, 0] = (h0*hhvv - second(metric, p, 2, 2)-second(metric, p, 3, 3))/2
        max_wave = max(max_wave, abs(wave))
        max_einstein = max(max_einstein, np.max(np.abs(ricci-target)))
        max_trace = max(max_trace, abs(hhvv+2*slope*dphi[1]/f))
        nonlinear_terms.append(dphi[1]**2/f)
    assert max(max_wave, max_einstein, max_trace) < 2e-6
    assert max(nonlinear_terms) > 0.01
    return {"test_points": 3, "all_ten_einstein_equations_KG_and_trace_tolerance": 2e-6,
            "nonzero_quadratic_vv_source_in_same_mode": True}


def jacobi_from_curvature(d, omega):
    # Independent transfer from tidal coefficient, not the point-function formula.
    def rhs(z):
        return np.array([z[1], -omega*omega*z[0]])

    state = np.array([0., 1.])
    du = d/80
    for _ in range(80):
        a = rhs(state)
        b = rhs(state + du*a/2)
        c = rhs(state + du*b/2)
        e = rhs(state + du*c)
        state += du*(a+2*b+2*c+e)/6
    return state[0]


def clock_window(ends, n):
    x, w = np.polynomial.legendre.leggauss(n)
    t = (x+1)/2
    weight = w*np.exp(-1/(t*(1-t)))
    tau = np.log(ends[0]) + t*math.log(ends[1]/ends[0])
    return np.exp(tau), weight/sum(weight)


def covariance(cfg, n, scale, band):
    early, w_e = clock_window(cfg["first_u"], n)
    late, w_l = clock_window(cfg["second_u"], n)
    up = scale*early[None, :]
    u = scale*late[:, None]
    h = u-up
    dv = (1/up-1/u)/(2*cfg["a"]**2)
    d = np.sin(cfg["omega"]*h)/cfg["omega"]
    if band:
        x, w = np.polynomial.legendre.leggauss(n)
        lo, hi = np.array(cfg["first_kv_positive_band"])*scale
        k = lo + (x+1)*(hi-lo)/2
        k = k[:, None, None]
        # Re[-i int dk k^2 exp(-ik dv)] at separated points.
        kernel = -np.sum(w[:, None, None]*k*k*np.sin(k*dv), axis=0)*(hi-lo)/2
    else:
        kernel = 2/dv**3
    # 4*slope^2/f^2 converts scalar derivatives to scalar curvature.
    slope_squared = 2*cfg["f"]*cfg["omega"]**2
    kernel = (4*slope_squared/cfg["f"]**2)*kernel/(8*math.pi**2*d)
    return float(w_l @ kernel @ w_e)


def compute():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    om = cfg["omega"]
    t = cfg["proper_time_scale_in_u"]
    assert t == 2 and cfg["a"] == 1
    low = cfg["second_u"][0]-cfg["first_u"][1]
    high = cfg["second_u"][1]-cfg["first_u"][0]
    bound = [1/math.cos(om*x) for x in (low, high)]
    jacobi_errors = [abs(jacobi_from_curvature(d, om)-math.sin(om*d)/om)
                     for d in (low, high, t*low, t*high)]
    assert max(jacobi_errors) < 1e-9
    results = {}
    for band in (False, True):
        label = "co_moved_nonzero_kv_band" if band else "local_unfiltered_derivative"
        ratios = []
        for n in cfg["quadrature_orders"]:
            old = covariance(cfg, n, 1, band)
            new = covariance(cfg, n, t, band)
            assert (old < 0 and new < 0) if band else (old > 0 and new > 0)
            ratios.append(new/(t*t*old))
        assert abs(ratios[0]-ratios[-1]) < 2e-9
        assert bound[0] < ratios[-1] < bound[1]
        results[label] = {"first_covariance": round(old, 9), "translated_covariance": round(new, 9),
                          "ratio_over_four": round(ratios[-1], 10)}
    max_dv = (1/cfg["first_u"][0] - 1/cfg["second_u"][1])/2
    cutoff = cfg["low_cut_check"]
    r = (cutoff*max_dv)**4/8
    return {"round": 2567, "coupled_mode": point_equations(om, cfg["f"]),
            "exact_enclosure_ratio_over_four": [round(v, 10) for v in bound],
            "minimum_fractional_separation_from_one": round(bound[0]-1, 10),
            "max_relative_real_kernel_omitted_below_kv_cut": round(r, 12),
            "window_results": results,
            "jacobi_RK4_independent_check_absolute_tolerance": 1e-9}


if __name__ == "__main__":
    ps = argparse.ArgumentParser()
    ps.add_argument("--check", action="store_true")
    args = ps.parse_args()
    data = (json.dumps(compute(), sort_keys=True, indent=2)+"\n").encode()
    out = HERE/"results.json"
    if args.check:
        if out.read_bytes() != data:
            raise SystemExit("2567 result mismatch")
    else:
        out.write_bytes(data)
    print("2567", hashlib.sha256(data).hexdigest()[:12])
