"""Check two opposed heat transfers, finite elastic recoil and an explicit work ladder."""
import argparse
import cmath
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = json.loads((HERE.parent / "2231/results.json").read_bytes())
SCALE = json.loads((HERE.parent / "2232/inputs.json").read_bytes())["physical_scale_example"]
OUTPUT = HERE / "independent_results.json"


def rounded(x):
    return float(f"{float(x):.11g}") + 0.


def finite_pulse_state(left_fraction, theta, recoil, direction, top):
    lower = np.diag(np.sqrt(np.arange(1, top + 1)), 1)
    eig, vectors = np.linalg.eigh(lower + lower.T)

    def kick(amplitude):
        return (vectors * np.exp(1j * amplitude * eig)) @ vectors.conj().T

    first, last = 1 - left_fraction, left_fraction
    if direction == -1:
        first, last = last, first
    evolution = np.exp(-1j * theta * np.arange(top + 1))
    state = kick(last * recoil) @ (evolution * kick(first * recoil)[:, 0])
    if left_fraction == .5 and theta == math.pi:
        vacuum = np.eye(top + 1, dtype=complex)[:, 0]
        assert np.allclose(state, vacuum, atol=1e-12)
        state = vacuum  # exact parity echoes the first kick
    momentum = 1j * (lower.T - lower) / (2 * recoil)  # units of incident momentum
    return state, momentum


def work_readouts(state, momentum, top, width):
    # Total-energy sectors j=top,...,top+width-1 have every mechanical level 0..top.
    # After both conserved kicks, mechanical n is paired with actual work level j-n.
    psi = np.zeros((top + 1, top + width), complex)
    for energy in range(top, top + width):
        for n, amp in enumerate(state):
            psi[n, energy - n] += amp / math.sqrt(width)
    marginal = psi @ psi.conj().T
    pop = np.abs(psi)**2
    assert np.isclose(pop.sum(), 1)
    assert np.allclose(pop.sum(axis=1), abs(state)**2)
    energy = np.arange(top + 1) @ pop.sum(axis=1)
    work_loss = top + (width - 1) / 2 - np.arange(top + width) @ pop.sum(axis=0)
    assert np.isclose(energy, work_loss)
    matched = 0j
    for j in range(top, top + width):
        shell = psi[np.arange(top + 1), j - np.arange(top + 1)]
        matched += np.vdot(shell, momentum @ shell)
    bare = np.trace(marginal @ momentum)
    assert np.isclose(bare, (1 - 1 / width) * matched)
    return bare.real, matched.real


def additive_source_check():
    # Direct rational row reduction, taking negative-heat runs first.
    selected, basis = [], {}
    heat_lows = [6*b + l for b in range(5) for l in range(3)]
    for sign in (-1, 1):
        for h in heat_lows:
            for w in range(2, 12):
                init = h if sign == 1 else h + 3
                normal = (1, w, init)
                jumped = (0, w+1-3*sign, init+3*sign)
                row = {}
                for offset, a, b in zip((0, 2, 18), normal, jumped):
                    row[offset+a] = Fraction(1)
                    row[offset+b] = Fraction(-1)
                while row:
                    pivot = min(row)
                    coeff = row[pivot]
                    if pivot not in basis:
                        basis[pivot] = {k: v/coeff for k,v in row.items()}
                        selected.append([sign, w, h])
                        break
                    for k, value in basis[pivot].items():
                        row[k] = row.get(k, 0) - coeff*value
                        if not row[k]:
                            del row[k]
    assert len(basis) == len(selected) == 29
    return {"rows_columns": [300, 51], "rational_rank": len(basis),
            "nullity": 51-len(basis), "negative_first_independent_settings": selected}


def run():
    heat = SOURCE["active"]["heat"]
    plus, minus = 125/504, 64/504
    assert np.allclose([heat["3"], heat["-3"], heat["0"]], [plus, minus, 315/504])
    top, recoil = 12, 1.
    rows = []
    for left in (.75, .25, .5):
        signs = [1, -1]
        states = [finite_pulse_state(left, math.pi, recoil, s, top) for s in signs]
        ground = np.abs(states[0][0][0])**2
        assert np.allclose(np.abs(states[0][0])**2, np.abs(states[1][0])**2)
        assert np.isclose(ground, math.exp(-(recoil * (2*left - 1))**2))
        channels = []
        for width in (1, 8):
            reads = [work_readouts(s, p, top, width) for s, p in states]
            weighted = plus * np.array(reads[0]) - minus * np.array(reads[1])
            channels.append([rounded(v) for v in weighted])
        marker = math.sqrt(ground)
        # Two orthogonal old heat/rotor outcomes: active and idle root histories.
        # Independent singular-value computation against the unobserved relative mode + work.
        history = np.array([.5, -1j * math.sqrt(.75) * marker])
        cross = np.outer(history, [1., 0.])
        fidelity = (1 + sum(np.linalg.svd(cross, compute_uv=False))) / 2
        assert np.isclose(fidelity, (1 + math.sqrt(.25 + .75*ground)) / 2)
        rows.append({"mL_over_total": left, "ground_given_actual_heat_jump": rounded(ground),
                     "one_quantum_given_actual_heat_jump": rounded(abs(states[0][0][1])**2),
                     "mean_extra_mechanical_quanta_given_jump": rounded(
                         np.arange(top+1) @ abs(states[0][0])**2),
                     "E_signQ_times_p_over_carrier_bare_relational_width1_width8": channels,
                     "optimal_Bell_when_only_extra_inaccessible_marker_is_support_and_work":
                     rounded(fidelity)})
    for theta in (.2, 1.1, 2.3, math.pi, 5.7):
        r = .4
        for sign in (1,-1):
            left = .75
            a,b = ((1-left,left) if sign == 1 else (left,1-left))
            alpha = 1j*r*(a*cmath.exp(-1j*theta)+b)
            state, p = finite_pulse_state(left, theta, r, sign, top)
            assert np.isclose(np.vdot(state,p @ state).real, alpha.imag/r)
            assert np.isclose(abs(state[0])**2, math.exp(-abs(alpha)**2))
    c, h = SCALE["c_SI"], SCALE["h_SI"]
    nu = 3*SCALE["energy_cell_frequency_hz"]
    p = h*nu/c
    mu, frequency, distance = .00075, 1000., .1
    phase = 2*math.pi*frequency*distance/c
    eta = p/math.sqrt(2*mu*(h/(2*math.pi))*2*math.pi*frequency)
    return {"additive_source_comparison": additive_source_check(),
            "finite_support_highest_allowed_level": top,
            "relative_impulse_p_over_sqrt_2mu_hbar_Omega": recoil,
            "active_source_jump_fraction": rounded(plus+minus),
            "half_period_design": rows,
            "direct_flight_scale_not_an_experiment": {
                "carrier_Hz": nu, "carrier_momentum_kg_m_per_s": rounded(p),
                "mu_kg": mu, "f_mech_Hz": frequency, "distance_m": distance,
                "phase_during_flight_rad": rounded(phase),
                "ground_state_kick_scale": rounded(eta),
                "maximum_signed_half_difference_of_mass_swap_quadratures_kg_m_per_s":
                    rounded((plus+minus)*.5*p*math.sin(phase/2)),
                "opposite_coherent_states_phase_space_separation":
                    rounded(2*eta*.5*math.sin(phase/2))}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    check = cli.parse_args().check
    payload = json.dumps(run(), indent=2) + "\n"
    if check:
        if OUTPUT.read_text(encoding="utf-8") != payload:
            raise SystemExit("2238 independent results differ")
    else:
        OUTPUT.write_bytes(payload.encode())
    print("2238 independent", hashlib.sha256(payload.encode()).hexdigest()[:12])
