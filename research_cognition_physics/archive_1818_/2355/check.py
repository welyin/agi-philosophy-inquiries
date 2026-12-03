"""Unitary pulse construction on the six physical spin halves, retaining any partner."""
import argparse
import hashlib
import json
import runpy
from itertools import product
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
I2 = np.eye(2)
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])/2


def kron_all(items):
    matrix = np.array([[1]])
    for item in items:
        matrix = np.kron(matrix, item)
    return matrix


def evolve(ham, time):
    val, vec = np.linalg.eigh(ham)
    return (vec*np.exp(-1j*time*val)) @ vec.conj().T


def matrix_norm(matrix):
    return np.linalg.norm(matrix, ord=2)


def simple(number):
    return float(f"{number:.10g}")


def calc():
    spec = json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    old = json.loads((ROOT/spec["single_contact"]).read_text(encoding="utf-8"))
    S = [[kron_all([op if k == leaf else I2 for k in range(6)]) for op in PAULI] for leaf in range(6)]
    def dot(operators1, operators2):
        return sum(a @ b for a, b in zip(operators1,operators2))
    A,B,C = [np.asarray(S[i])+S[i+1] for i in (0,2,4)]
    X, Y, Z = dot(A,B), dot(A,C), dot(B,C)
    ident = np.eye(64)
    s = np.array([0,1,-1,0])/np.sqrt(2)
    trip = np.column_stack([(np.kron(op,I2)-np.kron(I2,op))@s for op in PAULI])
    ptr = (trip @ trip.T / np.sqrt(3)).ravel()
    raw_pair = np.kron(s,s)
    crossed = raw_pair.reshape(2,2,2,2).swapaxes(0,2).ravel()
    assert np.isclose(abs(np.vdot(ptr,crossed))**2, 3/4)
    assert np.isclose(abs(np.vdot(raw_pair,crossed))**2, 1/4)
    basis_file = (ROOT/spec["single_contact"]).parent / old["physical_spin_basis"]
    old_columns = runpy.run_path(str(basis_file))["physical_basis"]()
    assert np.allclose(np.kron(s, ptr), old_columns[:,1])
    input_map = np.kron(trip,ptr[:,None])
    Jbc = B+C
    cas = dot(Jbc,Jbc)
    proj = [np.kron(np.eye(4),np.outer(ptr,ptr.conj())), None, None]
    # Spin of four leaves can be 0,1,2. Our preparation stays in both individual triplets.
    proj[1] = cas @ (6*ident-cas)/8
    proj[2] = cas @ (cas-2*ident)/24
    omega = np.sqrt(7)
    t = np.pi/omega
    flip_sq = 320/441
    phase = (2/3)*np.arcsin(np.sqrt((2/3)/(4*flip_sq*(1-flip_sq))))
    panel = 2*X+Z
    diff = X-Y
    assert matrix_norm((panel-diff+2*ident)@input_map) < 1e-13
    g0sq = np.linalg.norm(diff@input_map)**2/3
    assert np.isclose(g0sq, 16/3)
    pulse = evolve(panel,t)
    def branch(V,P):
        value = V.conj().T @ P @ V
        mean = np.trace(value).real/3
        assert matrix_norm(value-mean*np.eye(3)) < 1e-12
        return mean
    assert np.isclose(branch(pulse@input_map,proj[2]),flip_sq)
    assert abs(branch(pulse@input_map,proj[1])) < 1e-13
    final = pulse @ evolve(Z,phase) @ pulse @ input_map
    probs = [branch(final,P) for P in proj]
    assert np.allclose(probs,[1/3,0,2/3],atol=2e-13)
    # Compare physical channel on every matrix unit, retaining both coherent quadratures.
    V = np.einsum("ad,dbi->abi",trip.conj().T,final.reshape(4,16,3))
    assert matrix_norm(V.reshape(48,3).conj().T@V.reshape(48,3)-np.eye(3)) < 2e-13
    choi = np.einsum("abi,cbj->aicj",V,V.conj()).reshape(9,9)
    errors = []
    for i,j in product(range(3), repeat=2):
        unit = np.zeros((3,3))
        unit[i,j] = 1
        actual = V[:,:,i] @ V[:,:,j].conj().T
        expect = (np.trace(unit)*np.eye(3)+unit+unit.T)/5
        errors.append(matrix_norm(actual-expect))
    assert max(errors)<2e-13
    evals = np.linalg.eigvalsh(choi)
    assert np.allclose(evals,[0]*3+[2/5]*5+[1])
    # Pulse with equally weighted AB and AC would conserve the pointer Casimir exactly.
    assert matrix_norm((X+Y)@cas-cas@(X+Y)) < 2e-13
    gap = old["dimer_triplet_cost_over_J"]
    # Drift shifted by a scalar has norm at most 3*gap/2.
    norm_bound = 1.5*gap + 0.75
    coefficient = ((12*t)**2*2 + (4*phase)**2)*norm_bound**2/2
    segments = int(np.ceil(coefficient/spec["single_head_operator_norm_target"]))
    return {"singlet_pair_cross_swap_preparation_success":0.75,
            "pulse_times_Jt_over_hbar":[simple(t),simple(phase),simple(t)],
            "one_panel_transfer":simple(flip_sq),
            "exchange_couplings_squared_0to1_and_2to1":[simple(g0sq),simple(7-g0sq)],
            "pointer_probabilities_j0_j1_j2":[simple(probs[0]),0,simple(probs[2])],
            "unnormalized_Choi_spectrum":[0]*3+[0.4]*5+[1],
            "nine_matrix_units_pass_tolerance":2e-13,
            "panel_wall_time_Jt_over_hbar":simple(2*t+phase),
            "serial_bond_contact_time_Jt_over_hbar":simple(24*t+4*phase),
            "sufficient_slices_per_panel_for_serial_target":segments,
            "serial_bond_activations":20*segments,
            "serial_drift_gap_over_J":gap}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(calc(),indent=2)+"\n").encode()
    dst = ROOT/"results.json"
    if args.check:
        if raw != dst.read_bytes():
            raise SystemExit("2355 result mismatch")
    else:
        with dst.open("xb") as stream:
            stream.write(raw)
    print("2355",hashlib.sha256(raw).hexdigest()[:12])
