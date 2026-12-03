"""Recovery of full old operations at fixed availability of the classical history."""
import argparse
import hashlib
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I2 = np.eye(2)
CNOT = np.eye(4)[[0, 1, 3, 2]]
APPEND = np.eye(4)[:, [0,2]]
ENCODE = CNOT @ APPEND


def real(x):
    return round(float(x), 10)


def decoherence_test():
    masks = {}
    for x in (0,1):
        for y in (0,1):
            bit = x ^ y
            masks[x, y] = np.diag((1-bit, bit)) / np.sqrt(2)
    for j in range(2):
        for val in (0,1):
            effects = sum(k.T @ k for marker,k in masks.items() if marker[j] == val)
            assert np.allclose(effects, I2 / 2)
    bell_match = sum(abs(np.trace(k))**2 / 4 for k in masks.values())
    assert abs(bell_match - 0.5) < 1.e-13
    return {"each_classical_output_probability":0.5, "joint_probability_distinguishes_Z": True,
            "optimal_bell_return":real(bell_match)}


def problem(cfg):
    n = cfg["phase_histories"]
    bins = np.eye(n)
    hints = [(bins[j] + bins[(j + 1) % n]) / math.sqrt(2) for j in range(n)]
    phases = np.exp(2j * np.pi * np.arange(n) / n)
    a, b = cfg["local_x_rotation"], cfg["local_y_rotation"]
    ra = np.cos(a) * I2 - 1j*np.sin(a)*I2[::-1]
    rb = np.array([[np.cos(b),-np.sin(b)], [np.sin(b),np.cos(b)]])
    rotation = np.kron(ra, rb)
    branch = []
    for phase, hint in zip(phases, hints):
        split = rotation @ np.kron(np.diag([1, phase]), I2) @ ENCODE
        branch.append(np.kron(split, hint[:, None]) / np.sqrt(n))
    assert np.allclose(sum(k.conj().T @ k for k in branch), I2)
    return branch, hints, phases, rotation


def conflicts(branch):
    edges = []
    for i, x in enumerate(branch):
        for j in range(i, len(branch)):
            gram = x.conj().T @ branch[j]
            if np.linalg.norm(gram - I2 * np.trace(gram)/2) > 1.e-12:
                edges.append([i,j])
    return edges


def optimum(color, hints, phases):
    n = len(hints)
    unitaries = {}
    retained = 0.
    for label in set(color):
        x = sum(np.conj(phases[j]) * np.outer(hints[j], hints[j]) / n
                for j,c in enumerate(color) if c == label)
        u, sv, vh = np.linalg.svd(x)
        unitaries[label] = u @ vh
        retained += sum(sv)
    return (1 + retained)/2, unitaries


def physical_feedback(code, branch, rotation, controlled, expected):
    n = len(branch)
    # Invert both local choices, recombine by CNOT, and use the received code.
    inverse = np.kron(CNOT @ rotation.conj().T, np.eye(n))
    decoded = []
    for j,k in enumerate(branch):
        u = controlled[code[j]]
        gate = np.kron(np.diag([1,0]), np.eye(2*n)) + np.kron(np.diag([0,1]), np.kron(I2,u))
        physical = (gate @ inverse @ k).reshape(2,2,n,2)
        assert np.linalg.norm(physical[:,1,:,:]) < 1.e-13
        decoded.extend(physical[:,0,h,:] for h in range(n))
    actual = sum(abs(np.trace(k))**2 / 4 for k in decoded)
    z = np.diag([1,-1])
    for op in np.eye(4).reshape(4,2,2):
        got = sum(k @ op @ k.conj().T for k in decoded)
        want = expected * op + (1-expected) * z @ op @ z
        assert np.linalg.norm(got - want) < 1.e-12
    assert abs(actual - expected) < 1.e-12
    return actual


def calculate(cfg):
    branch, hints, phases, rotation = problem(cfg)
    n = len(branch)
    assert n == 5
    edges = conflicts(branch)
    assert edges == [[0,1],[0,4],[1,2],[2,3],[3,4]]
    analytic = [(31+3*math.sqrt(5))/40, (4+math.sqrt(1-math.sin(math.pi/5)**2/4))/5, 1.]
    rows = []
    for colors, (code, target) in enumerate(zip(cfg["deterministic_messages"], analytic), 1):
        menus = list(product(range(colors), repeat=n))
        feasible = sum(all(c[i]!=c[j] for i,j in edges) for c in menus)
        best = max(optimum(c,hints,phases)[0] for c in menus)
        given, controlled = optimum(code,hints,phases)
        assert abs(given - best) < 1.e-12 and abs(best - target) < 1.e-12
        feedback = physical_feedback(code, branch, rotation, controlled, target)
        rows.append({"labels":colors,"one_best_code":code,"total_codes":len(menus),
                     "exact_codes":feasible,"optimal_bell_match":real(target),
                     "decoder_bell_match":real(feedback),"minimal_half_diamond":real(1-target)})
    return {"permanent_pair_leak":decoherence_test(),"conflict_edges":edges,"codes":rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    data = calculate(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    out = HERE / "results.json"
    if opts.write:
        with out.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    if json.loads(out.read_text(encoding="utf-8")) != data:
        raise SystemExit("2675 numerical result mismatch")
    print("2675 main",hashlib.sha256(out.read_bytes()).hexdigest()[:12])


if __name__ == "__main__":
    main()
