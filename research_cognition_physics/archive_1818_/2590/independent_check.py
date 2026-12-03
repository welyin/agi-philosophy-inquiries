"""Positive dwell times and two physical on-site phase impulses on an 8x8 torus."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1., -1.])
I = np.eye(2)
PAULI = (X, Y, Z)
ALPHA, BETA = math.pi/4, math.pi/2


def axis(momentum, tag, winding=2):
    x, y = momentum
    if tag == 0:
        return np.array([0., 0., 1.])
    return np.array([tag*math.sin(winding*x)*math.sin(y), math.sin(winding*x)*math.cos(y),
                     math.cos(winding*x)])


def pauli_axis(n):
    return sum(a*s for a, s in zip(n, PAULI))


def spin_rate(k, tag, chi, winding=2):
    n0 = axis(k, tag, winding)
    n1 = axis(k+[ALPHA, 0.], tag, winding)
    n2 = axis(k+[0., BETA], tag, winding)
    u = math.cos(chi/2)*I - 1j*math.sin(chi/2)*pauli_axis(n1)
    rho = (I-pauli_axis(n0))/2
    upper = (I+pauli_axis(n2))/2
    return np.trace(upper @ u @ rho @ u.conj().T).real


def clean(x):
    return 0. if abs(x) < 1.e-10 else float(f"{x:.10g}")


def finite_torus(tag, duration):
    size = 8
    sites = np.array([[x, y] for x in range(size) for y in range(size)])
    k = 2*math.pi*sites/size
    f = np.exp(1j*sites@k.T)/size
    assert np.allclose(f.conj().T@f, np.eye(size**2))
    basis = np.kron(f, I)
    bands = np.zeros((2*len(sites), 2*len(sites)), complex)
    for i, momentum in enumerate(k):
        bands[2*i:2*i+2, 2*i:2*i+2] = pauli_axis(axis(momentum, tag))/2
    h = basis @ bands @ basis.conj().T
    unit = np.eye(len(h))
    upper = unit/2+h
    assert np.allclose(upper@upper, upper)
    i0 = size # Bloch label (1,0)
    _, spin = np.linalg.eigh(bands[2*i0:2*i0+2, 2*i0:2*i0+2])
    initial = np.kron(f[:, i0], spin[:, 0])
    impulses = [np.array([ALPHA, 0.]), np.array([-ALPHA, BETA])]

    def pulse(delta):
        # A physically specified bounded on-site potential, not a momentum relabel.
        phases = (sites@delta + math.pi)%(2*math.pi)-math.pi
        levels, vectors = np.linalg.eigh(duration*h - np.diag(np.repeat(phases, 2)))
        return (vectors*np.exp(-1j*levels))@vectors.conj().T

    first, second = (pulse(d) for d in impulses)
    observed = []
    for dwell in (math.pi/2, 3*math.pi/2):
        u = math.cos(dwell/2)*unit - 2j*math.sin(dwell/2)*h
        state = second @ u @ first @ initial
        upper_probability = np.vdot(state, upper @ state).real
        assert np.isclose(np.vdot(state, state), 1.)
        assert abs(upper_probability-spin_rate(k[i0], tag, dwell)) <= duration + 1.e-11
        observed.append(clean(upper_probability))
    return observed


def calculate():
    duration = .03
    systems = {}
    momenta = [np.array([.37, -.83]), np.array([.92, .44]), np.array([-1.11, .21])]
    for key, tag in (("specified_texture", 1), ("reflected_texture", -1),
                     ("fixed_orbital", 0)):
        k = np.array([math.pi/4, 0.])
        ideal = [spin_rate(k, tag, dwell) for dwell in (math.pi/2, 3*math.pi/2)]
        for test in momenta+[k]:
            ns = [axis(test+s, tag) for s in (np.zeros(2), [ALPHA, 0.], [0., BETA])]
            delta = spin_rate(test, tag, math.pi/2) - spin_rate(test, tag, 3*math.pi/2)
            assert np.isclose(delta, np.dot(ns[0], np.cross(ns[1], ns[2])))
            assert np.isclose(delta, -tag*math.sin(2*test[0])*math.sin(2*ALPHA)*math.sin(BETA))
        finite = finite_torus(tag, duration)
        systems[key] = {"ideal_upper_probabilities_short_long": [clean(p) for p in ideal],
                        "ideal_adiabatic_signed_half_shift_in_lattice_spacings": clean(
                            -2*math.pi*(ideal[0]-ideal[1])),
                        "finite_duration_upper_probabilities_short_long": finite}
    return {"periodic_control_lattice": [8, 8], "orbitals_at_each_physical_site": 2,
            "wavevector_in_units_of_inverse_lattice_spacing": ["pi/4", 0],
            "hbar_inverse_gap_units_pulse_duration": duration,
            "upper_probability_error_bound_each_dwell": duration,
            "difference_error_bound": 2*duration, "systems": systems,
            "alias_on_eight_columns": alias_check()}


def alias_check():
    for j in range(8):
        for y in (0., .37, math.pi):
            k = np.array([math.pi*j/4, y])
            assert np.allclose(axis(k, 1, 2), axis(k, 1, -6))
    holdout = np.array([math.pi/8, 0.])
    records = {}
    for winding in (2, -6):
        delta = (spin_rate(holdout, 1, math.pi/2, winding) -
                 spin_rate(holdout, 1, 3*math.pi/2, winding))
        assert np.isclose(delta, (-1 if winding==2 else 1)/math.sqrt(2))
        records[str(winding)] = {
            "large_system_shift_at_initial_kx_pi_over_4":
                clean(math.pi*winding*math.sin(winding*math.pi/4)),
            "sixteen_column_kx_pi_over_8_signed_upper_rate_difference": clean(delta)}
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = json.dumps(calculate(), ensure_ascii=False, indent=2)+"\n"
    name = HERE/"independent_results.json"
    if check:
        assert name.read_text(encoding="utf-8") == result
    else:
        name.write_text(result, encoding="utf-8")
    print("2590 independent OK", hashlib.sha256(result.encode()).hexdigest()[:12])
