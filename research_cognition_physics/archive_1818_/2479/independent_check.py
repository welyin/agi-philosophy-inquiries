"""Half-exposure: thermal calibration, source energy and two-body measurements."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1., -1.])
H0 = X
H1 = X + math.sqrt(5) * (I + Z) / 2
NZ = (2 * X + math.sqrt(5) * Z) / 3
NX = (-math.sqrt(5) * X + 2 * Z) / 3
NY = -Y


def evolve(h, time):
    e, u = np.linalg.eigh(h)
    return (u * np.exp(-1j * e * time)) @ u.conj().T


def expectation(state, observable):
    return float(np.trace(state @ observable).real)


def local(state):
    array = state.reshape(2, 2, 2, 2)
    return [array.trace(axis1=0, axis2=2), array.trace(axis1=1, axis2=3)]


def negative_weight(state):
    transposed = state.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
    return -min(0., float(np.linalg.eigvalsh(transposed)[0]))


def run(polarization, offset=0.):
    t = polarization
    source = (I - t * X) / 2
    half = math.pi
    free, bright = evolve(H0, half + offset), evolve(H1, half + offset)
    unitary = np.zeros((4, 4), complex)
    unitary[:2, :2], unitary[2:, 2:] = free, bright
    # Fixed at nominal exposure; this analyzer does not track a trial's clock error.
    relative_phase = -1j * np.exp(-1j * math.sqrt(5) * half / 2)
    remove_phase = np.kron(np.diag([1, relative_phase.conjugate()]), I)
    initial = np.kron((I + X) / 2, source)
    output = remove_phase @ unitary @ initial @ unitary.conj().T @ remove_phase.conj().T
    correlations = [np.kron(Z, NX), np.kron(-Y, NY), np.kron(X, NZ)]
    bell = (np.eye(4) + correlations[0] - correlations[1] + correlations[2]) / 4
    c = t * math.sqrt(5) / 3
    chsh = 2 * (correlations[2] + c * correlations[0]) / math.sqrt(1 + c * c)
    saved = np.kron(I, NZ)
    marked = (output + saved @ output @ saved) / 2
    source_end, logical_end = local(output)
    mark_source, mark_logical = local(marked)
    if offset == 0:
        assert np.max(abs(free.conj().T @ bright - relative_phase * NZ)) < 2e-14
        np.testing.assert_allclose([expectation(output, obj) for obj in correlations],
                                   [c, -c, 1], atol=2e-14)
        np.testing.assert_allclose(source_end, mark_source, atol=1e-14)
        np.testing.assert_allclose(logical_end, mark_logical, atol=1e-14)
        assert abs(negative_weight(marked)) < 1e-14
        assert abs(negative_weight(output) - c / 2) < 1e-14
        assert abs(expectation(source_end - source, H0) - 5 * t / 9) < 1e-14
    return [expectation(source_end - source, H0), negative_weight(output),
            expectation(output, bell), expectation(output, chsh), negative_weight(marked),
            expectation(marked, bell), expectation(marked, chsh)]


def calculate():
    names = ["source_energy_gain_over_hbar_g", "joint_negativity", "bell_fidelity",
             "chsh", "marked_negativity", "marked_bell_fidelity", "marked_chsh_same_settings"]
    rows = {str(t): dict(zip(names, map(lambda v: round(v, 11), run(t))))
            for t in (0., .25, .6, 1.)}
    err = .01
    bound = (3 + math.sqrt(5)) * err / 2
    sampled = min(run(.6, offset)[2] for offset in np.linspace(-err, err, 41))
    certified = rows["0.6"]["bell_fidelity"] - bound
    assert sampled >= certified > .5
    return {"round": 2479, "rows_by_input_thermal_polarization": rows,
            "dimensionless_clock_tolerance": err,
            "thermal_point_0.6_bell_rigorous_floor": round(certified, 11),
            "thermal_point_0.6_bell_grid_min_diagnostic": round(sampled, 11)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = json.dumps(calculate(), indent=2) + "\n"
    result = HERE / "independent_results.json"
    if args.check:
        assert result.read_text(encoding="utf-8") == payload
    else:
        result.write_text(payload, encoding="utf-8")
    print("2479 independent", hashlib.sha256(payload.encode()).hexdigest()[:12])
