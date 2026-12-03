"""Exact three-electron Hubbard evolution, including every doublon and hole."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
F = [word for word in range(256) if word.bit_count() == 3]
FI = {s: i for i, s in enumerate(F)}
SPINS = list(itertools.product(range(2), repeat=3))
SI = {s: i for i, s in enumerate(SPINS)}


def occ(word, site):
    return ((word >> (2*site)) & 3).bit_count()


def make_hamiltonian(bonds, interaction):
    h = np.diag([float(interaction*sum(occ(s, i) == 2 for i in range(4))) for s in F])
    for col, state in enumerate(F):
        for left, right in bonds:
            for src, dst in [(left, right), (right, left)]:
                for spin in (0, 1):
                    i, j = 2*src+spin, 2*dst+spin
                    if not state & (1 << i) or state & (1 << j):
                        continue
                    intermediate = state ^ (1 << i)
                    sign_power = ((state & ((1 << i)-1)).bit_count()
                                  + (intermediate & ((1 << j)-1)).bit_count())
                    h[FI[intermediate | (1 << j)], col] -= (-1)**sign_power
    assert np.array_equal(h, h.T)
    return h


def singlet_projector(s1, s2):
    exchange = np.zeros((8, 8))
    for index, spins in enumerate(SPINS):
        other = list(spins)
        other[s1], other[s2] = other[s2], other[s1]
        exchange[SI[tuple(other)], index] = 1
    return (np.eye(8)-exchange)/2


P12, P23, P13 = [singlet_projector(*pair) for pair in [(0, 1), (1, 2), (0, 2)]]


def response(effect):
    a = effect[SI[(0, 0, 0)], SI[(0, 0, 0)]].real
    b = effect[SI[(0, 1, 0)], SI[(0, 1, 0)]].real-a
    c = 2*(effect[SI[(0, 0, 1)], SI[(0, 0, 1)]].real-a)-b
    rebuilt = a*np.eye(8)+b*(P12+P23)+c*P13
    error = np.linalg.norm(effect-rebuilt, ord=2)
    assert error < 1e-10
    prob12, prob13 = a+1.25*b+0.25*c, a+0.5*b+c
    for p, prob in [(P12, prob12), (P23, prob12), (P13, prob13)]:
        assert np.linalg.norm(p@effect@p-prob*p, ord=2) < 1e-10
    return {
        "calibration_000_010_001": [a, a+b, a+0.5*(b+c)],
        "coefficients_a_b_c": [a, b, c],
        "spin_sector_eigenvalues_S32_S12triplet13_S12singlet13": [a, a+1.5*b, prob13],
        "singlet12_or23_arbitrary_third_arrival": prob12,
        "singlet13_arbitrary_third_arrival": prob13,
        "max_operator_error": error
    }


def calculate():
    config = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    model = config["model"]
    embedding = np.zeros((len(F), 8))
    for index, spins in enumerate(SPINS):
        state = sum(1 << (2*site+spin) for site, spin in zip([1, 2, 3], spins))
        embedding[FI[state], index] = 1
    masks = {"arrival": [occ(s, 2) == 0 for s in F],
             "arrival_without_doublon": [occ(s, 2) == 0 and max(occ(s, i) for i in range(4)) == 1 for s in F]}
    records, effects = {}, {}
    for mode in ("release", "hold"):
        h = make_hamiltonian(model[mode+"_bonds"], model["U_over_J"])
        energies, v = np.linalg.eigh(h)
        evolved = (v*np.exp(-1j*model["J_time_over_hbar"]*energies))@(v.T@embedding)
        assert np.linalg.norm(evolved.conj().T@evolved-np.eye(8), ord=2) < 1e-10
        effects[mode] = {}
        records[mode] = {}
        for name, mask in masks.items():
            selected = evolved[np.array(mask), :]
            effect = selected.conj().T@selected
            effects[mode][name] = effect
            records[mode][name] = response(effect)
    assert abs(records["release"]["arrival"]["calibration_000_010_001"][0]-
               math.sin(model["J_time_over_hbar"])**4) < 1e-10
    assert np.linalg.norm(effects["hold"]["arrival_without_doublon"], ord=2) < 1e-10
    e = effects["release"]["arrival"] - effects["hold"]["arrival"]
    answer = response(e)
    u = config["dimer"]["U_over_J"]
    root = math.sqrt(u*u+16)
    gap = (u+root)/2
    dipole_sq = 2*(1-u/root)
    p_hot, p_cold = 1/3, 1/5
    factor = p_hot*(1-p_cold)
    return {
        "fock_dimension": len(F), "dynamics": records, "release_minus_hold_arrival": answer,
        "dimer": {"gap_over_J": gap, "dipole_matrix_element_squared": dipole_sq,
                  "competing_small_line_over_J": (root-u)/2, "positive_ticket_factor": factor},
        "ticket13_and_arrival_for_singlet13_all_prepared": {
            mode: factor*records[mode]["arrival"]["singlet13_arbitrary_third_arrival"]
            for mode in ("release", "hold")},
        "ticket13_and_arrival_for_singlet13_release_minus_hold": factor*answer["singlet13_arbitrary_third_arrival"],
        "ticket12_and_arrival_for_singlet12_release_minus_hold": factor*answer["singlet12_or23_arbitrary_third_arrival"]
    }


def stable(value):
    if isinstance(value, dict):
        return {k: stable(v) for k,v in value.items()}
    if isinstance(value, list):
        return [stable(v) for v in value]
    if isinstance(value, (float, np.floating)):
        rounded = round(float(value), 10)
        return 0.0 if rounded == 0.0 else rounded
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = (json.dumps(stable(calculate()), ensure_ascii=False, indent=2)+"\n").encode("utf-8")
    target = HERE/"results.json"
    if args.check:
        if not target.exists() or target.read_bytes() != result:
            raise SystemExit("stored results differ")
    else:
        target.write_bytes(result)
    print(hashlib.sha256(result).hexdigest()[:12])
