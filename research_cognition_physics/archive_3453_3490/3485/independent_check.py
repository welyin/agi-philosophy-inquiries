"""Local wiring, two registered clock lines and finite inter-flavour transfer on a ring."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent
L = 16
LAMBDA = 64.
I2 = np.eye(2)
I4 = np.eye(4)
SX = np.array([[0., 1.], [1., 0.]])
SY = np.array([[0., -1j], [1j, 0.]])
SZ = np.diag([1., -1.])
G = np.kron(I2, (I2 + SX) / 2)


def from_registration():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    angle = json.loads((HERE / cfg["hopping"]).read_bytes())[-1]["root"]["angle"]
    masses = json.loads((HERE / cfg["masses"]).read_bytes())["same_spectrum_thermal_stress"]["original_masses"]
    return angle, np.array(masses)[cfg["mass_indices"]]


def gate(e, vectors, d):
    return (vectors * np.exp(-1j * d * e)) @ vectors.conj().T


def protocol(angle, masses, cells_moved, q):
    # Positive translation of a localized excitation by one actual detector.
    shift = np.roll(np.eye(L), 1, axis=0)
    shift3 = np.linalg.matrix_power(shift, 3)
    kinetic = (math.cos(angle) * (shift.T - shift) - math.sin(angle) * (shift3.T - shift3)) / 1j
    original = np.kron(kinetic, np.kron(SX, I2)) + np.kron(np.eye(L), np.kron(SZ, np.diag(masses)))
    wire = np.kron(np.eye(L), I4-G) + np.kron(np.linalg.matrix_power(shift, cells_moved), G)
    h = wire @ original @ wire.T
    uniform = np.ones(L)/math.sqrt(L)
    light = np.kron(uniform, [1., 0., 0., 0.])
    heavy = np.kron(uniform, [0., 1., 0., 0.])
    read_all_heavy = wire @ np.kron(np.eye(2*L), np.diag([0., 1.])) @ wire.T
    initial_energy = np.vdot(light, h @ light).real
    width = (masses[1]**2-masses[0]**2)/4
    shift_amplitude = width * math.sin(cells_moved * q) / q
    ops, rows = [], []
    for lab in (True, False):
        controls = []
        for weight in (np.cos(q*np.arange(L)), np.sin(q*np.arange(L))):
            profile = np.kron(np.diag(weight), I4)
            if not lab:
                profile = wire @ profile @ wire.T
            controls.append((profile @ h + h @ profile)/2)
        f, g = controls
        ops.append(1j*(f@g-g@f)/q)
        ef, vf = np.linalg.eigh(f)
        eg, vg = np.linalg.eigh(g)
        prediction = math.sin(LAMBDA*q*shift_amplitude)**2 if lab else 0.
        pulses = []
        for repeats in (32, 128, 512, 8192):
            d = math.sqrt(LAMBDA/(2 * repeats))
            uf = gate(ef, vf, d)
            ug = gate(eg, vg, d)
            w = ug.conj().T @ uf.conj().T @ ug @ uf
            wm = ug @ uf @ ug.conj().T @ uf.conj().T
            state = np.linalg.matrix_power(wm @ w, repeats) @ light
            detected = abs(np.vdot(heavy, state))**2
            pulses.append(dict(repeats=repeats, single_time=d, duration=8*repeats*d,
                               p_uniform_heavy=detected, p_all_heavy=np.linalg.norm(read_all_heavy @ state)**2,
                               net_source_work=np.vdot(state, h @ state).real-initial_energy))
        if lab and abs(shift_amplitude) > 1e-10:
            assert abs(pulses[-1]["p_uniform_heavy"]-prediction) < abs(pulses[0]["p_uniform_heavy"]-prediction)
        rows.append(dict(loading="local" if lab else "carried", ideal_transfer=prediction, runs=pulses))
    y = np.kron(np.eye(2*L), SY)
    expected = shift_amplitude * (wire @ y @ wire.T)
    residual = np.linalg.norm(ops[0]-ops[1]-expected, 2)
    assert residual < 4e-14
    return dict(cells_moved=cells_moved, q=q, coherent_signed_splitting=shift_amplitude,
                operator_error=residual, measurements=rows)


def solve():
    angle, masses = from_registration()
    return dict(cells=L, masses=masses.tolist(), effective_loop_duration=LAMBDA,
                configurations=[protocol(angle, masses, a, q) for a in (1, 2) for q in (math.pi/4, math.pi/2)])


def close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y) for x,y in zip(a,b))
    if isinstance(a, str):
        return a == b
    return math.isclose(a, b, rel_tol=2e-7, abs_tol=3e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = solve()
    dest = HERE / "independent_results.json"
    if check:
        assert close(result, json.loads(dest.read_bytes()))
        print("3485 independent OK: finite conditional translations, exact alias and finite flavour transfer")
    else:
        dest.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
