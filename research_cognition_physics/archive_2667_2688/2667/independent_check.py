"""Direct finite-register replay of the XY pulse and symmetry audits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def hopping(rails, a, b, imaginary=False):
    matrix = np.zeros((2**rails, 2**rails), complex)
    for word in range(2**rails):
        if (word >> a) & 1 and not (word >> b) & 1:
            other = word ^ (1 << a) ^ (1 << b)
            matrix[other, word] = 1j if imaginary else 1
            matrix[word, other] = matrix[other, word].conjugate()
    return matrix


def pulse(matrix, angle):
    spectrum, basis = np.linalg.eigh(matrix)
    return (basis * np.exp(-1j * angle * spectrum)) @ basis.conj().T


def via(rails, a, b, c, angle):
    swap = pulse(hopping(rails, a, c), np.pi / 2)
    return swap @ pulse(hopping(rails, c, b), angle) @ swap.conj().T


def same(a, b):
    assert np.linalg.norm(a - b) < 1e-11


def projector(vec):
    return np.outer(vec, vec.conjugate())


def trace_distance(a, b):
    return float(abs(np.linalg.eigvalsh(a - b)).sum() / 2)


def full_register():
    # a,b form the target, c,d the control, and rail e is borrowed.
    a, b, c, d, e = range(5)
    ids = np.arange(32)
    n_c = (ids >> c) & 1
    n_e = (ids >> e) & 1
    y = hopping(5, a, b, imaginary=True)
    swap = pulse(hopping(5, a, c), np.pi / 2)
    same(swap @ hopping(5, c, b) @ swap.conj().T, (1 - 2*n_c)[:, None]*y)
    bits = [2**i + 2**j for i in (d, c) for j in (a, b)]
    embedding = np.eye(32)[:, bits]
    base = np.array([[0, -1j], [1j, 0]])
    for angle in [-0.37, np.pi/2, 2.14]:
        physical = via(5, a, b, e, angle/2) @ via(5, a, b, c, -angle/2)
        same(physical, pulse((n_c - n_e)[:, None]*y, angle))
        ideal = np.eye(4, dtype=complex)
        ideal[2:, 2:] = pulse(base, angle)
        # The four columns include all spectator-correlated inputs.
        same(physical @ embedding, embedding @ ideal)
        same(physical[::-1, ::-1], physical)
    return {"raw_words": 32, "embedded_columns": 4, "pulse_angles": 3}


def vacancy():
    actual = via(3, 0, 1, 2, np.pi/4)
    rows = []
    for probability in [0.5, 0.625, 0.9, 0.99, 1.0]:
        errors = []
        for word in [1, 2]:
            output = probability * projector(actual[:, word])
            output += (1 - probability) * projector(actual[:, word + 4])
            reduced = output[:4, :4] + output[4:, 4:]
            wanted = np.array([0, 1 if word == 1 else -1, 1, 0])/np.sqrt(2)
            errors.append(trace_distance(reduced, projector(wanted)))
        lower = (1-abs(2*probability-1))/2
        same(np.array(errors), np.array([lower, lower]))
        rows.append([probability, round(lower, 9), round(max(errors), 9)])
    return rows


def connectivity():
    # Bipartition {a,b} | {c,d,e}. Check every allowed generator
    # in all excitation sectors, then insert the edge a-b.
    phase = np.array([1j**bin(word >> 2).count("1") for word in range(32)])
    for a in (0, 1):
        for c in (2, 3, 4):
            generator = -1j*phase.conjugate()[:, None]*hopping(5, a, c)*phase
            same(generator.imag, np.zeros((32, 32)))
            same(generator, -generator.T)
    desired = np.zeros(32, complex)
    desired[1], desired[2] = 1/np.sqrt(2), -1j/np.sqrt(2)
    gauge_vec = phase.conjugate()*desired
    bound = np.linalg.eigvalsh(projector(gauge_vec).real)[-1]
    same(bound, 0.5)
    state = pulse(hopping(5, 0, 1), np.pi/4)[:, 1]
    same(state, desired)
    return {"best_real_gauge_probability": round(float(bound), 9),
            "with_extra_edge_probability": round(float(abs(desired.conj() @ state)**2), 9)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = {"register": full_register(),
               "vacancy_probability_lower_achieved": vacancy(),
               "wiring": connectivity()}
    path = Path(__file__).with_name("independent_results.json")
    data = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if args.check:
        assert path.read_bytes() == data
    else:
        path.write_bytes(data)
    print("2667 independent PASS", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
