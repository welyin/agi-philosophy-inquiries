"""One thermal pulse, an intermediate clock, and a preserved initial-energy record."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from math import cos, pi, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-13, rtol=0)


def apparatus():
    # Slots A, B-bar and the new A-type leg. Swap only A with the new leg.
    eye = np.eye(27)
    singlet = np.eye(3).ravel() / sqrt(3)
    low = np.kron(np.outer(singlet, singlet), np.eye(3))
    high = eye - low
    exchange = eye.reshape(3, 3, 3, 27).swapaxes(0, 2).reshape(27, 27)
    transfer = high @ exchange @ low * 3 / sqrt(8)
    close(transfer.T @ transfer, low)
    zero = np.zeros_like(eye)
    generator = np.block([[zero, transfer], [transfer.T, zero]])
    bright = generator @ generator
    close(np.trace(bright), 6)
    half = np.eye(54) + (1/sqrt(2)-1)*bright - 1j*generator/sqrt(2)
    close(half @ half, np.eye(54)-bright-1j*generator)
    hot = np.kron(np.diag([0, 1]), eye)
    bare = hot + np.kron(np.eye(2), high)
    close(half @ bare, bare @ half)
    business_and_fuel = ((5/21)*low + (16/21)*high/8)/3
    initial = np.kron(np.diag([5/7, 2/7]), business_and_fuel)
    close(np.trace(initial), 1)
    close(half @ initial @ half.conj().T, initial)
    close(np.trace(bright @ initial), 20/147)
    return half, hot, bare, initial


def run_apparatus(angle, phase, intermediate_page):
    half, hot, bare, initial = apparatus()
    cold = np.eye(54)-hot
    thermal = [cold, hot]
    clock_plus = np.full((2, 2), .5)
    clock_z = np.diag([0, 1])
    clock_x = np.array([[0, 1], [1, 0]])
    # alpha is the independently set relative phase of the two resonance paths.
    at_clock_ground = hot + np.exp(1j*phase)*cold
    at_clock_excited = hot + np.exp(1j*(phase+angle))*cold
    middle = np.block([[at_clock_ground, 0*cold], [0*cold, at_clock_excited]])
    half = np.kron(np.eye(2), half)
    total = np.kron(np.eye(2), bare) + np.kron(clock_z, np.eye(54))
    close(half @ total, total @ half)
    close(middle @ total, total @ middle)
    projectors = [np.kron(np.eye(2), register) for register in thermal]
    unconditional = np.zeros((108, 108), dtype=complex)
    changed = np.zeros((2, 2))
    clock_matrix = np.zeros((2, 2), dtype=complex)
    for e, pre in enumerate(thermal):
        sample = np.kron(clock_plus, pre @ initial @ pre)
        sample = half @ sample @ half.conj().T
        if intermediate_page:
            sample = sum(proj @ sample @ proj for proj in projectors)
        sample = middle @ sample @ middle.conj().T
        sample = half @ sample @ half.conj().T
        unconditional += sample
        flip = projectors[1-e] @ sample @ projectors[1-e]
        reduced = np.trace(flip.reshape(2, 54, 2, 54), axis1=1, axis2=3)
        changed[e] = np.real(np.diag(reduced))
        clock_matrix += reduced
    close(np.trace(unconditional), 1)
    close(changed[0], changed[1])
    return changed, unconditional, float(np.trace(clock_matrix @ clock_x).real)


def calculate():
    weight = F(20, 147)
    rows = {}
    for name, angle, phase in [
        ("half_clock_period", pi, 0), ("quarter_clock_period", pi/2, 0),
        ("phase_budget_corner", pi+.1, .1),
    ]:
        coherent, downstream, x_coherent = run_apparatus(angle, phase, False)
        recorded, downstream_recorded, x_recorded = run_apparatus(angle, phase, True)
        # Includes the clock, business material, thermal register and template leg.
        close(downstream, downstream_recorded)
        close(coherent.sum(axis=0), [float(weight)*(1+cos(phase+n*angle))/4 for n in (0,1)])
        close(recorded.sum(axis=0), [float(weight)/4]*2)
        if phase == 0:
            close(x_coherent, float(weight)*(1+cos(angle))/2)
            close(x_recorded, float(weight)*(1+cos(angle))/4)
        rows[name] = {
            "coherent_flip_and_clock_0_or_1": np.round(coherent.sum(axis=0),12).tolist(),
            "marked_flip_and_clock_0_or_1": np.round(recorded.sum(axis=0),12).tolist(),
            "coherent_flip_weighted_clock_X": round(x_coherent,12),
            "marked_flip_weighted_clock_X": round(x_recorded,12),
            "same_complete_downstream_density_without_initial_label": True,
        }
    gap = float(weight)*(cos(.1)+cos(.2))/4
    return {
        "bright_weight": str(weight), "unconditioned_ready_trials": rows,
        "pi_coherent_flip_ground": str(weight/2), "pi_marked_flip_ground": str(weight/4),
        "pi_flip_probability_both": str(weight/2), "signed_score_gap_with_0p1_radian_budgets": round(gap,12),
        "strict_total_variation_budget_each_for_separation": round(gap/4,12),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2)+"\n").encode("utf-8")
    path = HERE / "independent_results.json"
    if args.check:
        if data != path.read_bytes():
            raise SystemExit("stored results differ")
    else:
        path.write_bytes(data)
    print("2063 heat-clock histories", hashlib.sha256(data).hexdigest()[:12])
