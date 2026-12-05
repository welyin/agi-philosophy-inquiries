"""A clamped impulse test on the original shell, allowing a velocity coupling."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-10, rtol=0)


def source():
    contacts = runpy.run_path(str(STAGE/"../archive_1818_1854/1823/check.py"))
    spin = runpy.run_path(str(STAGE/"../archive_1818_1854/1823"/contacts["INPUTS"]["previous_boundary_code"]))
    embeddings = contacts["embed_pairs"](spin)
    actions = [contacts["contact"](embeddings[j,5], math.pi/2).reshape(7,2,7,2)
               for j in (0,1,4)]
    gibbs = np.diag([.25]*2+[.1]*5)
    def term(x, y):
        coeff = gibbs
        for gate, a, b in zip(actions, x, y):
            coeff = sum(gate[:,i,:,a]@coeff@gate[:,i,:,b].conj().T for i in (0,1))
        return coeff
    direct = term((0,1,0),(0,0,1))-term((1,1,0),(1,0,1))
    delta = (40j/343)*(direct-direct.conj().T)
    close(delta[:2,:],0)
    close(delta[:,:2],0)
    delta = delta[2:,2:]
    mass2, _, _, _, _, dark, *_ = runpy.run_path(str(STAGE/"../archive_1818_1854/1853/check.py"))["physical_basis"]()
    close(mass2, 1)
    one = np.eye(5)
    def align(i,j):
        v = embeddings[i,j]
        s = one-2*v@v.conj().T
        return s@dark@s
    return delta, align(0,2), align(1,3)


def phase(q, angle):
    return np.eye(len(q)) + np.expm1(-1j*angle)*q


def advance(delta, q, angle):
    u = phase(q,angle)
    return u@delta@u.conj().T


def expect(observable, delta):
    v = np.trace(observable@delta)
    close(v.imag,0)
    return v.real


def calculate():
    delta, p, q = source()
    d = advance(delta,p,math.pi/2)
    eye = np.eye(5)
    x = .1
    gap = 2*math.sqrt(2)-2*math.sqrt(1+(1+x)**-2)
    slope = -2/((1+x)**3 * math.sqrt(1+(1+x)**-2))
    period = 2*math.pi/gap
    dark_delta = expect(q,d)
    close(dark_delta,-3/98)
    f0 = -slope*expect(eye-q,d)
    cp = 1j*(p@q-q@p)
    close(cp,cp.conj().T)
    close(cp.real,0)
    derivative = -1j*gap*(q@d-d@q)
    kick_unit = -expect(cp,derivative)
    # Source-blind, Hermitian velocity response; both inputs use the same A.
    cancel = -f0/kick_unit
    a = cancel*cp
    close(f0-expect(a,derivative),0)
    cross = q@d@(eye-q)
    cross_norm = np.linalg.svd(cross, compute_uv=False).sum()
    fractions = [0.,.25,.5,.75,1.,2.]
    table = {}
    for fraction in fractions:
        theta = 2*math.pi*fraction
        d1 = advance(d,q,theta)
        intrinsic = f0*fraction*period
        impulse = intrinsic-expect(a,d1-d)
        table[str(fraction)] = [intrinsic,impulse]
        close(np.abs(np.linalg.eigvalsh(d1-d)).sum(),
              4*abs(math.sin(theta/2))*cross_norm)
        if fraction in (1.,2.):
            close(impulse, intrinsic)
    time_error = .01*period
    budget = 1.
    bound = 4*budget*abs(math.sin(gap*time_error/2))*cross_norm
    endpoint_diff = advance(d,q,2*math.pi+gap*time_error)-d
    ev, v = np.linalg.eigh(endpoint_diff)
    a_opt = budget*(v*np.sign(ev))@v.conj().T
    close(expect(a_opt, endpoint_diff),bound)
    # A real translating coordinate can defeat the period subtraction,
    # without having to learn the source sign. Both kinetic eigenmasses stay positive.
    rail, mass_x, mass_y, velocity = 110., 300., 300., 1.
    cross_mass = slope/velocity**2
    assert 2*period*velocity < rail and abs(cross_mass)*rail < math.sqrt(mass_x*mass_y)
    close(f0-cross_mass*velocity**2*dark_delta,0)
    close(f0-cross_mass*(velocity/2)**2*dark_delta,3*f0/4)
    return {
        "source_dark_contrast": dark_delta, "gap": gap, "strain_slope": slope,
        "period": period, "bare_signed_force_contrast": f0,
        "one_period_signed_impulse_contrast": period*f0,
        "i_commutator_momentum_feedback": {
            "per_unit_A_initial_extra_force": kick_unit,
            "coefficient_cancelling_entire_initial_force_contrast": cancel,
            "A_operator_norm": np.linalg.norm(a,2),
            "bare_then_competed_integrated_by_period_fraction": table},
        "sharp_finite_timing": {"off_diagonal_nuclear_norm": cross_norm,
            "radius_mod_identity_on_A": budget, "duration_error_max": time_error,
            "max_hidden_impulse_at_1pct_period_error": bound,
            "max_total_impulse_change_relative_to_target_including_delay":
            bound+abs(f0)*time_error,
            "minimum_signed_impulse_magnitude_at_budget":
            abs(f0)*period-bound-abs(f0)*time_error},
        "unmonitored_finite_moving_mass": {
            "rail_coordinate_max": rail, "positive_diagonal_inertias": [mass_x,mass_y],
            "coefficient_of_y_xdot_ydot_Q": cross_mass,
            "initial_y_speed": velocity, "initial_y_kinetic_energy": mass_y*velocity**2/2,
            "force_contrast_at_y_speed_zero_half_one": [f0,3*f0/4,0.]}
    }


def clean(x):
    if isinstance(x, dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return round(float(x),10)
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    r = clean(calculate())
    content = json.dumps(r, indent=2, ensure_ascii=False)+"\n"
    path = HERE/"independent_results.json"
    if args.check:
        assert json.loads(path.read_bytes()) == r
    else:
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
    print(hashlib.sha256(content.encode()).hexdigest()[:12])
