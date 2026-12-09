"""Propagate on every wheel, matter and logical-source site and close an ordered path."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OMEGA = np.exp(2j * np.pi * np.arange(8) / 8)
HOPS = np.array([1, math.sqrt(1.5), math.sqrt(1.5), 1])
BASE = json.loads((HERE.parent / "2932/inputs.json").read_bytes())
INVENTORY = json.loads((HERE.parent / "2930/inputs.json").read_bytes())
COUNTS = np.array(INVENTORY["central_counts"])
OUTER = math.asin(INVENTORY["synthetic_outer_X"]) / (2 * INVENTORY["dt_outer_ramsey"])
WEAK = OUTER * (COUNTS[:-1] + COUNTS[1:]) / sum(COUNTS[:2])
UNIT = 2 * math.pi / BASE["length"]
Q = -(BASE["positive_beam_mode"] - BASE["negative_beam_mode"]) * UNIT
V, B, TIME = INVENTORY["thermal_v"], BASE["origin_resonant_half_gap"], 2.3
LAYOUTS = {"one_tooth": [1, 1, 1, 1], "outer_two_teeth": [2, 1, 1, 2]}


def offsets(teeth):
    # The central station starts in wheel state 0. Keep absolute rather than mod-8 offsets.
    right = np.r_[0, np.cumsum(teeth)]
    return right - right[2]


def generator(a, teeth, tau, q, park):
    out = np.zeros_like(a)
    for col, step in enumerate(teeth):
        strength = np.empty((3, 1, 2), complex)
        strength[:] = HOPS[col]
        strength[1, 0, :] += 1j * tau * np.array([-1, 1]) * WEAK[col]
        out[:, col+1] += strength * np.roll(a[:, col], step, axis=1)
        out[:, col] += strength.conj() * np.roll(a[:, col+1], -step, axis=1)
    out[1:] += V / math.sqrt(2) * a[:-1]
    out[:-1] += V / math.sqrt(2) * a[1:]
    flip = B * np.exp(1j * q * np.arange(-2, 3))[:, None] * OMEGA
    out[:, :, :, 1] += flip * a[:, :, :, 0]
    out[:, :, :, 0] += flip.conj() * a[:, :, :, 1]
    out[:, :, :, 1] += (park * UNIT * q / BASE["support_mass"]) * a[:, :, :, 1]
    return out


def propagate(a, teeth, tau, q, park):
    # All 240 amplitudes are allocated, without projecting onto r=f(m).
    dt = TIME / 8
    for _ in range(8):
        term = a.copy()
        state = a.copy()
        for power in range(1, 25):
            term = (-1j * dt / power) * generator(term, teeth, tau, q, park)
            state += term
        a = state
    return a


def orbital(a):
    result = np.zeros_like(a)
    for col, hop in enumerate(HOPS):
        result[:, col] += hop * a[:, col+1]
        result[:, col+1] += hop * a[:, col]
    result[:-1] += (V / math.sqrt(2)) * a[1:]
    result[1:] += (V / math.sqrt(2)) * a[:-1]
    return result


def experiment(teeth, tau, q, park):
    delta = park * UNIT * q / BASE["support_mass"]
    source = np.array([[0., B], [B, delta]])
    e, eig = np.linalg.eigh(source)
    seed = np.zeros((3, 5, 8, 2), complex)
    seed[1, 2, 0] = eig[:, 0]
    eta = offsets(teeth)
    final = propagate(seed, teeth, tau, q, park)
    transported = np.zeros_like(final)
    for col, n in enumerate(eta):
        transported[:, col] = np.roll(final[:, col], -n, axis=1)
    assert np.linalg.norm(transported[:, :, 1:]) < 2e-14
    assert abs(np.linalg.norm(final) - 1) < 4e-14
    def mean(a, transformed):
        return float(np.vdot(a, transformed).real)
    # Legible control accounting: pin (zero orbital H), decode, restore the bare real orbit.
    receipt = float(np.linalg.norm(transported @ eig[:, 1])**2)
    gap = float(e[1]-e[0])
    energy_active = mean(final, generator(final, teeth, tau, q, park))
    energy_pin_before = mean(final, final @ source.T)
    energy_pin_after = mean(transported, transported @ source.T)
    orbit_final = mean(transported, orbital(transported))
    pulse_work = energy_pin_before-energy_active
    conversion_work = energy_pin_after-energy_pin_before
    release_work = orbit_final
    assert abs(energy_active-e[0]) < 2e-13
    assert abs(conversion_work) < 3e-13
    assert abs(pulse_work+conversion_work+release_work-orbit_final-gap*receipt) < 3e-13
    return dict(probability=receipt, source_gap=gap, receiver_energy=gap*receipt,
                pinning_work=pulse_work, decode_ideal_bare_work=conversion_work,
                restoring_real_orbit_work=release_work,
                net_switch_work=pulse_work+conversion_work+release_work,
                decoded_wheel_zero=float(np.linalg.norm(transported[:, :, 0])**2)), transported


def ordered_loop(teeth):
    # Two arms use identical numbers of directed hops and source exchanges. Thus the
    # four hopping and two flipping pi pulses have the same common transfer phase.
    bell = np.eye(8, dtype=complex)/math.sqrt(8)
    def arm(actions):
        w = bell.copy()             # First index is wheel; second is inaccessible partner.
        col = 2
        s = 0
        for g in actions:
            if g == "R":
                w = np.roll(w, teeth[col], axis=0)
                col += 1
            elif g == "L":
                col -= 1
                w = np.roll(w, -teeth[col], axis=0)
            else:
                local = np.exp(1j*Q*(col-2)) * OMEGA
                w *= (local if s == 0 else local.conj())[:, None]
                s = 1-s
        assert col == 2 and s == 0
        return w
    a, b = arm("RRFLLF"), arm("RRLLFF")
    z = np.vdot(b, a)
    gamma = 2*Q+(teeth[2]+teeth[3])*math.pi/4
    assert abs(z-np.exp(1j*gamma)) < 5e-15
    assert np.linalg.norm(a-z*bell) < 5e-15
    return dict(phase=math.atan2(z.imag, z.real), quadratures=[(1+z.real)/2, (1+z.imag)/2],
                joint_wheel_partner_restoration_error=float(np.linalg.norm(a-z*bell)))


def calculate():
    assert sum(COUNTS) == 32 and abs(Q+math.pi/2)<2e-15
    control = json.loads((HERE.parent / "2932/results.json").read_bytes())["original_32_source_material_settings"]
    all_rows = {}
    for label, teeth in LAYOUTS.items():
        for park in [0, 640]:
            plus, f_plus = experiment(teeth, 1, Q, park)
            minus, f_minus = experiment(teeth, -1, Q, park)
            overlap = np.vdot(f_minus, f_plus)
            p = (plus["probability"]+minus["probability"])/2
            # Initial tau+ and tau- entangled with orthogonal remote records.
            all_rows[f"{label}/p{park}"] = dict(known_tau_plus=plus, known_tau_minus=minus,
                bell_tau_partner_unfiltered_ticket=p,
                tau_partner_coherence_relative_to_launch=[float(overlap.real), float(overlap.imag)])
    # Independent baseline: turn off the wheel transport; Z on the occupied r=0 is identity.
    for park in [0,640]:
        given = next(x for x in control if x["kick"] < 0 and
                     abs(x["initial_support_momentum_minus_branch"]-park*UNIT) < 1e-10)
        zero, _ = experiment([0]*4, 1, Q, park)
        assert abs(zero["probability"]-given["joint_excitation_probability"]) < 2e-13
    # Integral norm bound by triangle for the independent finite probe class.
    bound = 2 + 2*max(WEAK) + V+B+640*UNIT*abs(Q)/BASE["support_mass"]
    one = math.exp(bound*TIME/8)*(bound*TIME/8)**25/math.factorial(25)
    intrinsic = 8*one*(1+one)**7
    # This conditional calibration is per full transfer, including conditional phases,
    # port overlaps and recovery of every control and witness except the path flag.
    pulse_err = .001
    dq = BASE["momentum_transfer_error"]+abs(Q)*BASE["spacing_error"]+BASE["momentum_transfer_error"]*BASE["spacing_error"]
    digits = {k:ordered_loop(v) for k,v in LAYOUTS.items()}
    # Each arm contains 6 transfers, and both interfere; a difference <=12 eps in
    # their overlap changes each probability by <=6 eps. A two-spacing phase has
    # derivative at most 1/2 in an interferometric probability.
    sampling = math.sqrt(math.log(8/.01)/(2*200000))
    half = 6*pulse_err+dq+.001+sampling
    return dict(negative_q=Q, launch_condition="central position; wheel r=0; real 2932 origin-energy ground",
        heldout_lattice=all_rows, ordered_outer_station_loops=digits,
        taylor_global_vector_norm_error=intrinsic,
        ordered_loop_halfwidth=dict(each_controlled_pulse_operator_error=pulse_err,
        local_recoil_phase_halfwidth_per_spacing=dq, analyzer_probability_error=.001,
        statistic_per_layout_and_quadrature=sampling, total_per_quadrature=half,
        jointly_with_probability=.99, shots_per_layout_quadrature=200000))


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys() == y.keys()
        for k in x:
            compare(x[k],y[k])
    elif isinstance(x,list):
        assert len(x) == len(y)
        for a,b in zip(x,y):
            compare(a,b)
    elif isinstance(x,str):
        assert x == y
    else:
        assert math.isclose(x,y,abs_tol=3e-12,rel_tol=2e-11),(x,y)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=calculate()
    file=HERE/"independent_results.json"
    if args.check:
        compare(result,json.loads(file.read_bytes()))
        print("PASS: 240-state transport, signed loops, Bell partners, energy receipts")
    else:
        file.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")

