"""Stationary mediator spectrum, finite loading, and a returned packet on four stops."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def projection(ket):
    return np.outer(ket, ket.conj())


def packet(unitary):
    return unitary.reshape(-1) / math.sqrt(3)


def rotation(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def pulse(h, duration):
    e, v = np.linalg.eigh(h)
    return (v * np.exp(-1j * duration * e)) @ v.conj().T


def energy(s, t):
    return -0.5 - math.sqrt(0.25 + t*t + t*s)


def ramp(s, t, steps, duration, hold):
    """Exact invariant (two internal components) x (two positions) subspace."""
    left = np.array([1, 0])
    right = np.array([s, math.sqrt(1-s*s)])
    h0 = np.diag([-1., 0., 0., 0.])
    change = np.zeros((4, 4))
    change[:2, 2:] = change[2:, :2] = -t*np.eye(2)
    change[2:, 2:] = -projection(right)
    load = np.eye(4)
    for k in range(steps):
        lam = (k+0.5)/steps
        load = pulse(h0 + lam*change, duration/steps) @ load
    h = h0 + change
    e, v = np.linalg.eigh(h)
    loaded = load[:, 0]
    parked = pulse(h, hold) @ loaded
    # Each individual step is symmetric in this real basis; reverse order at positive time.
    restored = load.T @ parked
    weight = float(abs(np.vdot(v[:, 0], loaded))**2)
    fringe = np.vdot(loaded, parked)
    assert abs(e[0] - energy(s,t)) < 1e-12
    assert abs(fringe - np.exp(-1j*e[0]*hold)) < 2*(1-weight) + 2e-13
    return dict(ground_population=weight, returned_location_and_internal_probability=abs(restored[0])**2,
                idle_returned_location_and_internal_probability=abs((load.T @ loaded)[0])**2,
                fringe_real=fringe.real, fringe_imag=fringe.imag,
                balanced_x_plus_probability=(1+fringe.real)/2)


def stop_experiment(left, right, seed, link, t):
    n = len(seed)
    zero = np.zeros((n, n), dtype=complex)
    hop = np.block([[zero, -t*link.conj().T], [-t*link, zero]])
    transfer = pulse(hop, np.pi/(2*t))
    start = np.r_[seed, np.zeros(n)]
    rows, output = {}, []
    for a in range(2):
        for b in range(2):
            l, r = left[a], right[b]
            ha = np.block([[-projection(l), zero], [zero, zero]])
            hb = np.block([[zero, zero], [zero, -projection(r)]])
            h = ha + hb + hop
            overlap = abs(np.vdot(r, link @ l))
            ground = np.linalg.eigvalsh(h)[0]
            assert abs(ground - energy(overlap,t)) < 1e-12
            one_trip = transfer @ pulse(hb, np.pi) @ transfer @ pulse(ha, np.pi)
            result = one_trip @ one_trip @ start
            amplitude = np.vdot(start, result)
            assert abs(amplitude.imag) < 2e-13 and abs(abs(amplitude)-1) < 2e-13
            rows[f"{a}{b}"] = dict(overlap=overlap, energy_over_g=ground, returned_amplitude=amplitude.real)
            output.append(result)
    packets = np.array(output)/2
    rotor = packets @ packets.conj().T
    x = np.array([[0, 1], [1, 0]])
    z = np.diag([1, -1])
    witness = np.trace(rotor @ (np.kron(x,z)+np.kron(z,x))).real
    return rows, witness


def report():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    t = cfg["hopping_in_gap_units"]
    s = math.sqrt(cfg["overlap_11_squared"])
    theta = math.acos(math.sqrt(s))
    d = np.diag(np.exp(2j*np.pi*np.arange(3)/3))
    rot = rotation(theta)
    left = [packet(np.eye(3)), packet(d)]
    right = [left[0], packet(rot @ d @ rot.T)]
    neutral = np.eye(cfg["internal_dimension"])
    twisted = np.kron(rot, rot.conj())
    rows, genuine = stop_experiment(left, right, left[1], neutral, t)
    competitor, wrong = stop_experiment(left, right, left[1], twisted, t)
    assert abs(genuine-2)<2e-13 and abs(wrong)<2e-13
    k = math.sqrt(0.25+t*t+t*s)
    torque = -t*math.sin(2*theta)/(2*k)
    h = 1e-5
    finite_diff = (energy(math.cos(theta-h)**2,t)-energy(math.cos(theta+h)**2,t))/(2*h)
    assert abs(torque-finite_diff) < 2e-10
    total = 4*np.pi + 2*np.pi/t
    error = 4*np.pi*cfg["per_stop_projector_width"] + total*cfg["two_rotor_kinetic_rms_residual_over_g"]
    outputs = dict(passive_and_pulsed=rows, rotated_link=competitor,
                   mixed_energy_difference_over_g=energy(1,t)+energy(s,t)-2*energy(0,t),
                   clamped_right_torque_over_g=torque, first_gap_at_11_over_g=k-math.sqrt(.25+t*t-t*s),
                   pure_source_ramps={label:ramp(ov,t,cfg["load_steps"],cfg["load_duration_in_hbar_over_g"],
                                               np.pi*cfg["hold_duration_pi_in_hbar_over_g"]) for label,ov in [("aligned",1.),("11",s)]},
                   pulse_duration_g_over_hbar=total, code_isometry_error_bound=error,
                   two_rotor_XZ_plus_ZX=genuine, rotated_link_XZ_plus_ZX=wrong,
                   two_rotor_witness_lower_bound_at_input_errors=2-4*error)
    def tidy(value):
        if isinstance(value, dict):
            return {k:tidy(v) for k,v in value.items()}
        return 0.0 if abs(value)<5e-12 else round(float(value),11)
    return tidy(outputs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    data = report()
    target = HERE/"results.json"
    if args.check:
        assert json.loads(target.read_bytes()) == data
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print(hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:12])
