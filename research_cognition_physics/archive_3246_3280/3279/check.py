"""Temporal transfer and two physical unit-charge transfers on one compact link."""
import argparse
import json
from math import acos, cos, cosh, exp, isclose, pi, sin
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def spectral_step(h, duration):
    energies, states = np.linalg.eigh(h)
    return (states * np.exp(-duration * energies)) @ states.conj().T


def operators(background, hopping):
    basis = [(a, b, flux) for a in (0, 1) for b in (0, 1) for flux in range(-1, 4)]
    left = np.diag([flux + 2 - a - b + background for a, b, flux in basis])
    right = np.diag([-flux + a + b for a, b, flux in basis])
    physical = np.flatnonzero((left.diagonal() == 0) & (right.diagonal() == 0))
    projected = []
    for particle in range(2):
        hop = np.zeros((len(basis), len(basis)))
        for i, state in enumerate(basis):
            if state[particle] == 0 and state[2] < 3:
                target = list(state)
                target[particle] = 1
                target[2] += 1
                j = basis.index(tuple(target))
                hop[i, j] = hop[j, i] = -hopping
        assert all(np.array_equal(g @ hop, hop @ g) for g in (left, right))
        projected.append(hop[np.ix_(physical, physical)])
    states = [basis[i] for i in physical]
    assert states == [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 2)]
    return states, projected


def evaluate():
    p = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    d, j, total = p["first_flux_gap"], p["hopping"], p["total_euclidean_time"]
    time = p["pulse_time_in_pi_over_2J"] * pi / (2*j)
    states, (hop_a, hop_b) = operators(p["background_units_at_left"], j)
    a_right = np.diag([a for a, _, _ in states])
    initial = np.eye(4)[:, 0]
    records = {}
    for model, gaps in (("diffusion", [0, d, 4*d]), ("Haar_jump", [0, d, d])):
        electric = np.diag([gaps[f] for _, _, f in states])
        first = spectral_step(electric + hop_a - d*a_right, 1j*time) @ initial
        assert isclose(abs(first[2])**2, 1, abs_tol=1e-13)
        final = spectral_step(electric + hop_b, 1j*time) @ first
        delta = gaps[2] - gaps[1]
        omega = np.hypot(j, delta/2)
        prob = float(abs(final[3])**2)
        assert isclose(prob, (j*sin(time*omega)/omega)**2, abs_tol=1e-13)
        # Same Euclidean rectangle obtained by two oriented transfers separated by a hold.
        transfer = spectral_step(electric, total)
        rectangle = [float(transfer[k,k]/transfer[0,0]) for k in (2, 3)]
        assert np.allclose(rectangle, np.exp(-total*np.array(gaps[1:])))
        exact = spectral_step(electric + hop_a + hop_b, total)
        errors = {}
        for n in p["subdivisions"]:
            dt = total/n
            half = spectral_step(electric, dt/2)
            step = half @ spectral_step(hop_a + hop_b, dt) @ half
            errors[str(n)] = float(np.linalg.norm(np.linalg.matrix_power(step,n)-exact, ord=2))
        assert max(list(errors.values())[1:]) < list(errors.values())[0]
        assert list(errors.values())[-1] < 1e-4
        records[model] = {"time_rectangles_q1_q2": rectangle,
                          "free_second_transfer_energy": delta,
                          "p_both_right_flux_two": prob,
                          "mean_final_flux": float(sum(s[2]*abs(x)**2 for s,x in zip(states,final))),
                          "symmetric_product_operator_errors": errors}
    realized = {}
    for ratio in p["attainable_gap_ratios"]:
        if ratio == 4:
            gaps = [d*n*n for n in (1,2)]
        else:
            angle = acos(ratio/2-1)
            rate = d/(1-cos(angle))
            gaps = [rate*(1-cos(n*angle)) for n in (1,2)]
        assert np.allclose(gaps, [d, ratio*d])
        realized[str(ratio)] = gaps
    scaling = {str(a): {str(n): exp(-d*n*(total/n)**a) for n in p["subdivisions"]}
               for a in p["scaling_exponents"]}
    return {"physical_dimension": len(states), "euclidean_and_real_time": records,
            "gap_pairs_at_fixed_first_gap": realized,
            "free_q1_rectangle_for_step_exponent": scaling,
            "independent_Haar_reset_single_matter_diagonal": {
                str(n): cosh(j*total/n)**n for n in p["subdivisions"]}}


def compatible(actual, expected):
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(compatible(v,expected[k]) for k,v in actual.items())
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(compatible(v,w) for v,w in zip(actual,expected))
    return isclose(actual, expected, rel_tol=3e-8, abs_tol=2e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    destination = HERE / "results.json"
    if args.check:
        assert compatible(result, json.loads(destination.read_text(encoding="utf-8")))
        print("3279 temporal harmonics, local Gauss law, charge pulses and continuum product verified")
    else:
        destination.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
