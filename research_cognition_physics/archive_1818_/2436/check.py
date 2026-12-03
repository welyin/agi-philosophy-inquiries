"""Read round 2434; compare number-state, position and finite-force predictions."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss

HERE = Path(__file__).resolve().parent


def oscillator_cross(k, size=22):
    """Oscillator matrix element <0|sin(kX)|1>."""
    annihilator = np.diag(np.sqrt(np.arange(1, size)), 1)
    values, modes = np.linalg.eigh(annihilator + annihilator.T)
    return ((modes * np.sin(k * values)) @ modes.T)[0, 1]


def real_space(r, ka, kb, angle):
    # Joint density relative to independent standard normal variables.
    nodes, weights = hermgauss(35)
    x = (np.sqrt(2) * nodes)[:, None]
    y = x.T
    p = np.outer(weights, weights) / np.pi * (
        (x*x + y*y)/2 + r*x*y*np.cos(angle))
    assert p.min() >= -1e-15
    assert np.isclose(p.sum(), 1)
    return float(np.sum(p*np.sin(ka*x)*np.sin(kb*y)))


def metrology(si):
    g, hbar = si["G_m3_kg_s2"], si["hbar_J_s"]
    mass, probe = si["endpoint_mass_kg"], si["probe_mass_kg"]
    r, d, ball = si["probe_radius_m"], si["half_separation_m"], si["endpoint_ball_radius_m"]
    assert 0 < ball < min(r-d, d/2)
    w = 2*np.pi*si["frequency_Hz"]
    time = si["number_of_half_periods"]*np.pi/w
    x0 = np.sqrt(hbar/(mass*w))
    grad = -g*mass*((r-d)**-2 - (r+d)**-2 + 2*d/(r*r+d*d)**1.5)/2
    def potential(q):
        u = d+q/2
        return -g*mass*(1/(r-u)+1/(r+u)-2/np.sqrt(r*r+u*u))
    dq = 1e-6*d
    assert np.isclose((potential(dq)-potential(-dq))/(2*dq),grad,rtol=2e-6,atol=0)
    rate = probe*grad*x0/hbar
    strength = 2*rate*np.sin(w*time/2)/w
    # Reciprocal point-probe interactions through finite spherical source ends.
    def linearization_error(n_probes):
        total_probe_mass = n_probes*probe
        shift_x = 4*g*mass*total_probe_mass*x0/(hbar*w*(r-d)**2)
        coefficient = g*mass*total_probe_mass/(2*ball**3)
        return 4*coefficient*time*x0**2/hbar*(3+2*np.sqrt(2)*shift_x+shift_x**2)
    delta_r = 1.5
    parity_gap = delta_r*strength**2*np.exp(-strength**2)
    mixed_gap = delta_r*np.sqrt(2/np.pi)*abs(strength)*np.exp(-strength**2/2)
    single_err = linearization_error(1)
    twin_err = linearization_error(2)
    assert 2*single_err < mixed_gap and 2*twin_err > parity_gap
    # Branch X,+Z and Y,-Z. Per-flag self phases excluded.
    zz = -g*probe**2*time/(4*hbar*r)*(.5-1/np.sqrt(2))
    return {"zero_point_m":x0,"differential_potential_gradient_m_s2":grad,
            "ramsey_rate_signed_s_inverse":rate,"window_seconds":time,
            "signed_strength":strength,"absolute_history_gap_two_flags":parity_gap,
            "absolute_history_gap_near_sign_and_far_flag":mixed_gap,
            "one_probe_uniform_sphere_error_bound_per_history":single_err,
            "two_probes_uniform_sphere_error_bound_per_history":twin_err,
            "direct_probe_ZZ_angle_rad":zz,
            "additional_quanta_ideal_symmetric_force_per_meter":strength**2/4}


def compute():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    rows=json.loads((HERE/cfg["material"]).read_bytes())["two_cases"]
    acquired=json.loads((HERE/cfg["ring_work_source"]).read_bytes())
    assert acquired["joint_input_success"] == "1/3"
    ka, kb = cfg["test_phase_strengths"]
    cs = []
    for row in rows:
        r = row["displacement_correlation"]
        assert np.isclose(row["relative_displacement_second_moment"],4-2*r)
        values = []
        for theta in cfg["phase_offset_radians"]:
            yy = r*ka*kb*np.exp(-(ka*ka+kb*kb)/2)*np.cos(theta)
            nearby = r*np.sqrt(2/np.pi)*kb*np.exp(-kb*kb/2)*np.cos(theta)
            expected = r*oscillator_cross(ka)*oscillator_cross(kb)*np.cos(theta)
            assert max(abs(yy-real_space(r,ka,kb,theta)), abs(yy-expected)) < 1e-12
            values.append({"theta":round(theta,9),"YY":round(yy,12),
                           "material_sign_and_Y":round(nearby,12),
                           "prob_equal_far_flags":round((1+yy)/2,12)})
        cs.append({"r":r,"preparation_sign":row["preparation_sign"],"registered":values})
    # At any offset, source-root acceptance is independent of later device yield.
    assert all(abs(row["registered"][-1]["YY"]) < 1e-12 for row in cs)
    return {"round":2436,"initial_source_acceptance":acquired["joint_input_success"],
            "dimensionless_benchmarks":cs,
            "illustration_SI":{k:float(f"{v:.11g}") for k,v in metrology(cfg["illustrative_SI"]).items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = (json.dumps(compute(), ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()
    target=HERE/"results.json"
    if args.check or target.exists():
        assert target.read_bytes() == out
    else:
        with target.open("xb") as stream:
            stream.write(out)
    print("2436 primary",hashlib.sha256(out).hexdigest()[:12])


if __name__ == "__main__":
    main()
