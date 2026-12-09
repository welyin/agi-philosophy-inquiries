"""Central pair source, free flight and a freely rotating relative guide (hbar=1)."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def widths(mass, cfg):
    mu = mass / 2
    omega = math.sqrt(cfg["target_spring_constant"] / mu)
    relative_mass = 2 * mass * cfg["source_mass"] / (2 * mass + cfg["source_mass"])
    return omega, math.sqrt(1 / (2 * mu * omega)), relative_mass


def flight(cfg, mass, angle):
    omega, s, relative_mass = widths(mass, cfg)
    q = cfg["flight_q"]
    k = cfg["flight_incoming_k"]
    longitudinal = q / 2 + 2 * relative_mass * omega / q
    transverse = math.sqrt(k*k - longitudinal**2)
    energy_released = (longitudinal**2 - (longitudinal - q)**2)/(2*relative_mass)
    z, w = np.polynomial.hermite.hermgauss(44)
    x, y = math.sqrt(2)*s*z[:, None], math.sqrt(2)*s*z[None, :]
    weight = np.outer(w, w)/math.pi
    kick = 2*np.cos((x*math.cos(angle)+y*math.sin(angle))*q/2)*weight
    elastic = kick.sum()
    ratios = [float(np.sum(kick*poly)/elastic) for poly in
              ((x*x-y*y)/(2*s*s), x*y/s**2, (x*x+y*y)/(2*s*s)-1)]
    scale = -s*s*q*q/8
    np.testing.assert_allclose(ratios, scale*np.array([math.cos(2*angle),
                               math.sin(2*angle), 1]), atol=5e-15)
    np.testing.assert_allclose(energy_released, 2*omega, atol=3e-15)
    return dict(mass=mass, angle_over_pi=angle/math.pi, omega=omega,
                incoming_parallel=longitudinal, incoming_transverse=transverse,
                outgoing_k=math.hypot(longitudinal-q, transverse),
                energy_released=energy_released, elastic_form_factor=elastic,
                amplitudes_C_S_breathing_over_elastic=ratios,
                analyzer_C_plus_S_intensity_over_elastic=(ratios[0]+ratios[1])**2/2)


def calibration(R, s, cfg):
    z, w = np.polynomial.hermite.hermgauss(48)
    x, y = math.sqrt(2)*s*z[:, None], math.sqrt(2)*s*z[None, :]
    a, v = cfg["pair_potential_width"], cfg["pair_potential_amplitude"]
    pot = sum(v*np.exp(-((R+sign*x/2)**2+y*y/4)/(2*a*a)) for sign in (-1, 1))
    weight = pot*np.outer(w, w)/math.pi
    vg = np.sum(weight)
    vq = np.sum(weight*(x*x+y*y)**2/(8*s**4))
    odd_split = np.sum(weight*(x*x-y*y)/s**2)
    return vg, vq, odd_split


def radial(n, m, z):
    m = abs(m)
    old = np.zeros_like(z)
    new = np.ones_like(z)
    for j in range(n):
        old, new = new, ((2*j+1+m-z)*new - (j+m)*old)/(j+1)
    return (-1)**n*math.sqrt(math.factorial(n)/math.factorial(n+m))*z**(m/2)*new


def ring(cfg, R, J, cutoff, nrad, nang, t0):
    omega, s, relative_mass = widths(cfg["target_endpoint_mass"], cfg)
    I = relative_mass*R**2
    basis = [(n, m) for m in range(-cutoff, cutoff+1, 2)
             for n in range((cutoff-abs(m))//2+1)]
    initial = basis.index((0, 0))
    final = basis.index((0, J))
    u, w = np.polynomial.laguerre.laggauss(nrad)
    r = s*np.sqrt(2*u[:, None])
    cosphi = np.cos(2*math.pi*np.arange(nang)/nang)
    a, v = cfg["pair_potential_width"], cfg["pair_potential_amplitude"]
    pot = sum(v*np.exp(-(R*R+r*r/4+sign*R*r*cosphi)/(2*a*a)) for sign in (-1, 1))
    coeff = np.fft.rfft(pot, axis=1).real/nang
    polys = np.array([radial(n, m, u) for n, m in basis])
    V = np.empty((len(basis), len(basis)))
    for i, (_, m) in enumerate(basis):
        for j in range(i+1):
            mm = basis[j][1]
            V[i, j] = V[j, i] = np.dot(w*polys[i]*polys[j], coeff[:, abs(m-mm)])
    target = np.array([omega*(2*n+abs(m)) for n, m in basis])
    internal_m = np.array([m for _, m in basis])
    rotor = (J-internal_m)**2/(2*I)
    energies, states = np.linalg.eigh(np.diag(target+rotor)+V)
    init = states[initial]
    def evolved(time):
        # Relative to the common bare ground convention at time zero.
        return states@(np.exp(-1j*energies*time)*init)
    psi = evolved(t0)
    prob = abs(psi)**2
    d_int = float(prob@target)
    d_kin = float(prob@rotor-rotor[initial])
    d_pot = float(np.vdot(psi, V@psi).real-V[initial, initial])
    half = cfg["timing_fractional_half_width"]*t0
    amp = init*states[final]
    de = energies[:, None]-energies[None, :]
    p_avg = np.sum(np.outer(amp, amp)*np.cos(de*t0)*np.sinc(de*half/math.pi))
    reverse = np.dot(states[initial]*np.exp(-1j*energies*t0),states[final])
    assert abs(reverse-psi[final]) < 2e-12
    assert abs(d_kin+d_int+d_pot) < 1e-12
    return dict(J=J, cutoff=cutoff, nrad=nrad, nang=nang, dimension=len(basis),
                V_initial_final=V[initial,final], target_probability=prob[final],
                zero_rotor_probability=np.sum(prob[internal_m==J]),
                amplitude=[psi[final].real,psi[final].imag], mean_time_window_probability=p_avg,
                initial_probability=prob[initial], target_L=prob@internal_m,
                source_L=J-prob@internal_m, source_kinetic_change=d_kin,
                internal_energy_change=d_int, central_potential_change=d_pot)


def compute(cfg):
    omega, s, relative_mass = widths(cfg["target_endpoint_mass"], cfg)
    lo, hi = cfg["radius_bracket"]
    def detuning(R):
        vg, vq, _ = calibration(R, s, cfg)
        return 2/(relative_mass*R*R)+vg-2*omega-vq
    assert detuning(lo)>0>detuning(hi)
    for _ in range(55):
        mid = (lo+hi)/2
        if detuning(mid)>0:
            lo=mid
        else:
            hi=mid
    R=(lo+hi)/2
    vg,vq,odd = calibration(R,s,cfg)
    predicted=odd/(2*math.sqrt(2))
    t0=math.pi/(2*abs(predicted))
    rings=[ring(cfg,R,J,*grid,t0) for grid in cfg["ring_numerics"] for J in (2,-2)]
    for i in range(0,len(rings),2):
        plus,minus=rings[i:i+2]
        np.testing.assert_allclose(plus["amplitude"],minus["amplitude"],atol=5e-11)
        np.testing.assert_allclose(plus["V_initial_final"],predicted,atol=2e-13)
    fits=[flight(cfg,m,math.pi*a) for m in cfg["flight_masses"] for a in cfg["flight_angles_pi"]]
    return dict(flight=fits, fixed_radius=R, relative_mass=relative_mass,
                radius_squared_inertia=relative_mass*R**2, V_ground=vg,V_Q=vq,
                static_odd_centroid_difference=odd, predicted_coupling=predicted,
                predicted_read_time=t0,ring=rings)


def compare(a,b):
    if isinstance(a, dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=2e-8,atol=2e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=compute(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    out=HERE/"results.json"
    if args.check:
        compare(result,json.loads(out.read_text(encoding="utf-8")))
        print("3655 OK")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
