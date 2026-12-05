"""Propagate canonical covariant momenta, including a flat clock-relabeling test."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def clean(x):
    return round(float(x), 10) if abs(x) > 5e-11 else 0.0


def geometry(u, r, form):
    if form == "flat":
        return np.log(1 + 0.2*u), 1
    return 0.035*u*np.cos(0.25*r), 0.82 + 0.04*np.sin(0.6*u)/r


def hamilton(state, r, L, form):
    u, pu, pr = state[:3]
    psi, chi = geometry(u, r, form)
    return -np.exp(-psi)*pu*pr + 0.5*chi*pr**2 + 0.5*(L/r)**2


def tangent(state, r, L, form):
    u, pu, pr = state[:3]
    psi, chi = geometry(u, r, form)
    vel = -np.exp(-psi)*pu + chi*pr
    step = 1e-22
    off = state.astype(complex)
    off[0] += 1j*step
    duH = hamilton(off, r, L, form).imag/step
    drH = hamilton(state, r+1j*step, L, form).imag/step
    du = -np.exp(-psi)*pr/vel
    energy = -pu/(np.exp(psi)*np.sqrt(chi))
    mu = vel/(np.sqrt(chi)*energy)
    ps, cs = geometry(u+1j*step, r, form)
    log_w = np.exp(-psi)*(ps.imag/step*(1-mu) +
                          0.5*cs.imag/step/chi*(1-mu)**2)/(chi*mu)
    return np.array([du, -duH/vel, -drH/vel, log_w])


def propagate(form, mu0):
    a, b = 2.0, 5.0
    u0 = 0.25
    psi0, chi0 = geometry(u0, a, form)
    w0 = np.exp(psi0)*np.sqrt(chi0)
    state = np.array([u0, -w0, -(1-mu0)/np.sqrt(chi0), 0.0])
    L = a*np.sqrt(1-mu0**2)
    initial_h = hamilton(state, a, L, form)
    steps = 384
    h = (b-a)/steps
    for i in range(steps):
        r = a+i*h
        k1 = tangent(state, r, L, form)
        k2 = tangent(state+h*k1/2, r+h/2, L, form)
        k3 = tangent(state+h*k2/2, r+h/2, L, form)
        k4 = tangent(state+h*k3, r+h, L, form)
        state += h*(k1+2*k2+2*k3+k4)/6
    u, pu, pr, log_ratio = state
    psi, chi = geometry(u, b, form)
    energy = -pu/(np.exp(psi)*np.sqrt(chi))
    error = abs(log_ratio - np.log(-pu/w0))
    assert error < 5e-10 and abs(hamilton(state, b, L, form)-initial_h) < 5e-10
    if form == "flat":
        f = lambda t: t+0.1*t*t
        delay = np.sqrt(b*b-L*L)-np.sqrt(a*a-L*L)-(b-a)
        assert abs(f(u)-f(u0)-delay) < 5e-10
        assert abs(energy-1) < 5e-10
    return {"coordinate_delay":clean(u-u0), "W_ratio":clean(-pu/w0),
            "actual_local_endpoint_energy":clean(energy), "log_ratio_residual":clean(error)}


def evaluate():
    mu0 = 0.72
    mus = np.array([mu0, 0.762, 0.859, 0.941, 0.99])
    weights = np.array([1.1, .2, .6, .3, 1.2])
    j = sum(weights*mus)
    same = sum(weights*(1-mus)**2)
    opposite = sum(weights*(1+mus)**2)
    assert abs(opposite-same-4*j) < 1e-12
    assert same/j <= (1-mu0)**2/mu0
    # Spherical warp-product formula R_kk=2 Gamma^r_kk/r on base-null k.
    u, r = .43, 3.17
    def orbit(u, r):
        psi, chi = geometry(u, r, "dynamic")
        return np.array([[-np.exp(2*psi)*chi, -np.exp(psi)], [-np.exp(psi), 0]])
    g = orbit(u, r)
    inv = np.linalg.inv(g)
    cs = 1e-22
    dg = [orbit(u+1j*cs,r).imag/cs, orbit(u,r+1j*cs).imag/cs]
    cr = np.empty((2,2))
    for i in range(2):
        for k in range(2):
            cr[i,k] = sum(inv[1,l]*(dg[i][k,l]+dg[k][i,l]-dg[l][i,k])/2 for l in range(2))
    psi, chi = geometry(u,r,"dynamic")
    kp = np.array([0,np.sqrt(chi)])
    km = np.array([2*np.exp(-psi)/np.sqrt(chi),-np.sqrt(chi)])
    geom_difference = 2*(km@cr@km-kp@cr@kp)/r
    chi_u = geometry(u+1j*cs,r,"dynamic")[1].imag/cs
    assert abs(geom_difference-4*chi_u/(r*np.exp(psi)*chi))<1e-12
    flat = propagate("flat", mu0)
    assert abs(flat["W_ratio"]-1) > 0.01
    # In the calibrated flat retarded clock any positive angular delay can
    # switch a sufficiently short registration gate completely off.
    b0 = 2e-3
    exact = b0**2*(1/(2+np.sqrt(4-b0*b0))-1/(5+np.sqrt(25-b0*b0)))
    assert exact > 0
    return {"round":2770, "independent_method":"canonical null Hamiltonian",
            "clock_relabeling_flat":flat, "time_and_radius_dependent":propagate("dynamic", mu0),
            "mu_min":mu0, "mixed_same_direction_over_j":clean(same/j),
            "direct_R_minus_minus_minus_R_plus_plus":clean(geom_difference),
            "edge_ring_maximum":clean((1-mu0)**2/mu0),
            "impact_0_002_exact_flat_delay":clean(exact),
            "short_gate_width":clean(exact/2), "radial_hit_and_oblique_miss":True}


if __name__ == "__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--check", action="store_true")
    check = arg.parse_args().check
    raw=(json.dumps(evaluate(), indent=2)+"\n").encode()
    file=HERE/"independent_results.json"
    if check:
        assert raw == file.read_bytes()
    else:
        file.write_bytes(raw)
    print("2770 independent", hashlib.sha256(raw).hexdigest()[:12])
