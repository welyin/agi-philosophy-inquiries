"""Independent four spinors, scale factors and null-arrival integration."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


DIR = Path(__file__).resolve().parent
C = 4.0
R = np.array([math.sqrt(800), 60.0])[:, None]
Q = math.sqrt(45)
K = 1 / 72000
E0 = np.hypot(Q, R)
H0 = math.sqrt(K * (30 + E0.sum()) / 3)


def initial():
    # Normalize (E+r,q), then use this spinor in both axes.
    pairs = np.stack((E0[:, 0]+R[:, 0], np.full(2, Q)), axis=-1)
    pairs /= np.linalg.norm(pairs, axis=1)[:, None]
    psi = np.repeat(pairs[:, None, :], 2, axis=1)
    return np.r_[np.ones(3), np.full(3, H0), np.zeros(2), psi.ravel()].astype(complex)


def evaluate(y, fraction):
    a = y[:3].real
    psi = y[8:].reshape(2, 2, 2)
    k = Q / a[:2]
    hpsi = np.stack((R*psi[..., 0]+k*psi[..., 1],
                     k*psi[..., 0]-R*psi[..., 1]), axis=-1)
    norm = (psi.conj()*psi).real.sum(axis=-1)
    spin_x = 2*(psi[..., 0].conj()*psi[..., 1]).real
    rho = (30 + np.dot(np.sum((psi.conj()*hpsi).real, axis=(0, 2)), fraction))/a.prod()
    pressure = np.r_[fraction*k*np.sum(spin_x, axis=0), 0.]/a.prod()
    return rho, pressure, hpsi, norm


def derivative(y, fraction):
    rho, pressure, hpsi, _ = evaluate(y, fraction)
    a, h = y[:3].real, y[3:6].real
    dh = K*(pressure + 0.5*(rho-pressure.sum()))-h*h.sum()
    return np.r_[h*a, dh, 1/a[:2], -1j*hpsi.ravel()/C]


def advance(y, dt, frac):
    a = derivative(y, frac)
    b = derivative(y+dt*a/2, frac)
    c = derivative(y+dt*b/2, frac)
    d = derivative(y+dt*c, frac)
    return y+dt*(a+2*b+2*c+d)/6


def solve(p):
    # Keep the rest-energy phases in the amplitudes and monitor their norm.
    y = initial()
    frac = np.array([1-p, p])
    times = np.full((2, 2), np.nan)
    max_defect = max_norm = 0.
    steps = 4096
    dt = 12 / steps
    for i in range(steps):
        nxt = advance(y, dt, frac)
        rr, _, _, norm = evaluate(nxt, frac)
        h = nxt[3:6].real
        max_defect = max(max_defect, abs(np.dot(h, np.roll(h, 1))-K*rr))
        max_norm = max(max_norm, float(np.max(abs(norm-1))))
        for j in range(2):
            if np.isnan(times[j, 0]) and nxt[6+j].real >= 8:
                left, right = 0., dt
                for _ in range(34):
                    mid = (left+right)/2
                    if advance(y, mid, frac)[6+j].real >= 8:
                        right = mid
                    else:
                        left = mid
                z = advance(y, right, frac)[j].real-1
                times[j] = [(i*dt+right)/C, z]
        y = nxt
    assert np.isfinite(times).all() and max_defect < 1e-8 and max_norm < 1e-6
    return times, max_defect, max_norm


def verify():
    main = json.loads((DIR/"results.json").read_text(encoding="utf-8"))
    cert = main["analytic_certificate"]
    # Bootstrap pressure lower bound computed directly from signed arc endpoints.
    upper = math.exp(H0*12+(2/3)*K*Q*12**2)
    beta0 = np.arctan(Q/R)
    beta_min = np.arctan(Q/(upper*R))
    assert np.all(2*beta_min > beta0)
    pressure_min = (Q/upper)*np.sin(2*beta_min-beta0).sum()
    vol_max = math.exp(36*H0)
    rate = K*pressure_min/vol_max
    z_min = math.expm1(32*rate)
    delay_min = math.exp(-36*H0-32*rate)*rate*8**3/(6*C)
    np.testing.assert_allclose([pressure_min, z_min, delay_min],
                               [cert["V_Py_all_y_lower"], cert["all_y_redshift_contrast_lower"],
                                cert["all_y_clock_delay_lower"]], rtol=1e-12)
    shares = Q**2/E0[:, 0]
    slopes = [-4*H0*shares.sum(), -H0*np.dot(shares, 5-Q**2/E0[:, 0]**2)]
    np.testing.assert_allclose(slopes, cert["initial_all_y_pressure_slope_dirac_collisionless"])
    assert slopes[0] > slopes[1]
    rows = []
    for row in main["numerical_same_initial_data"]:
        p = row["p_y"]
        val, defect, norm = solve(p)
        mismatch = float(np.max(np.abs(val-row["axis_x_y_arrival_tau_redshift"])))
        assert mismatch < 5e-8
        delta = val[1]-val[0]
        if p == 1.0:
            assert delta[0] > delay_min and delta[1] > z_min
        if p == 0.5:
            assert np.max(abs(delta)) < 1e-12
        rows.append(dict(p_y=p, spinor_delay_redshift=delta.tolist(),
                         maximum_arrival_or_shift_discrepancy=mismatch,
                         spinor_norm_defect=norm, hamiltonian_constraint_defect=float(defect)))
    return dict(pressure_lower=float(pressure_min), clock_delay_lower=delay_min,
                redshift_lower=z_min, slopes_Q_C=slopes, spinor_receivers=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    p.add_argument("--check", action="store_true")
    cfg = p.parse_args()
    obj = verify()
    target = DIR/"independent_results.json"
    if cfg.write:
        target.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    if cfg.check:
        assert obj == json.loads(target.read_text(encoding="utf-8"))
    print("2798 independent spinor check passed", obj["clock_delay_lower"])
