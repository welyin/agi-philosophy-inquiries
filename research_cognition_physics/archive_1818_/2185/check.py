"""Replay a single material pulse using the actual birth router, then read the old B slot."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[2]/DATA["source_verification_directory"]))
from seed_orientation_join import J, SAME, OPPOSITE, scatter_write_unscatter
from quantum_recursive_ports import ENCODE, V
from quantum_loop_inheritance import controlled_flip

I = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])
Y = -1j*J
H = np.array([[1., 1.], [1., -1.]])/np.sqrt(2)
K = np.kron
SWAP = np.eye(4)[[0, 2, 1, 3]]
CNOT = controlled_flip("S")
P0, P1 = np.diag([1., 0.]), np.diag([0., 1.])


def same(left, right):
    if not np.allclose(left, right, atol=3e-13, rtol=0):
        raise AssertionError(float(np.max(np.abs(left-right))))


def clean_number(x):
    return round(float(np.real(x)), 12)


def birth_join():
    # Exercise the inherited 32-by-32 router on all original input columns,
    # with a two-bit material spare, a separate flag and a blank memory.
    seed = np.zeros((2, 4, 4, 2, 4))
    seed[0, :, 0, 0, :] = np.eye(4)
    joined = scatter_write_unscatter(seed)
    same(scatter_write_unscatter(joined, inverse=True), seed)
    F = joined[0, :, 0, :, :].reshape(8, 4)
    same(F.T@F, np.eye(4))
    same(F.T@K(np.eye(4), X)@F, K(I, Z))
    same(OPPOSITE@ENCODE, ENCODE)
    same(SAME@ENCODE, np.zeros_like(ENCODE))
    # Verify the old H decomposition before building controlled J on B's material.
    same(CNOT@V@controlled_flip("R")@K(Z, I), K(H, I))
    decoder = K(Z, I)@CNOT@K(H, I)@CNOT
    zero_b = K(I, np.array([[1.], [0.]]))
    same(decoder@ENCODE, zero_b)
    expected_plus = K(np.eye(4), np.ones((2, 1))/np.sqrt(2))
    same(F@zero_b, expected_plus@(np.sqrt(2)*SAME@zero_b))
    return F, zero_b


def pulse_test(F, zero_b, components):
    a, x, y, z = np.array(components)/np.linalg.norm(components)
    U = a*I-1j*(x*X+y*Y+z*Z)
    CZ = K(I, H)@CNOT@K(I, H)
    J_control = CZ@CNOT
    same(J_control, K(P0, I)+K(P1, J))
    logical = J_control.T@K(I, U)@J_control
    target = K(P0, U)+K(P1, U.conj())
    same(logical, target)
    same(-logical, K(P0, -U)+K(P1, (-U).conj()))

    # A,B,m,T at the join. After returning m: A,B,T. Clear the old-A rotation.
    all_inputs = K(zero_b, I)
    correct_a = K(I, P0)+K(J.T, P1)
    emit = K(correct_a, I)@K(F.T, I)@K(np.eye(4), logical)@K(F, I)@all_inputs
    even, odd = (U+U.conj())/2, (U-U.conj())/2
    same(emit, K(I, np.vstack((even, odd))))
    for gate, weight in [(even, a*a+y*y), (odd, x*x+z*z)]:
        same(gate.conj().T@gate, weight*I)

    # Actual root temporarily parked in T (third slot); A and T interchange back.
    swap_at = np.eye(8).reshape(2, 2, 2, 8).swapaxes(0, 2).reshape(8, 8)
    empty_a = K(np.array([[1.], [0.]]), I)
    same(swap_at@all_inputs@K(I, [[1.], [0.]]),
         K(np.eye(4)[:, :1], I))
    after = (swap_at@emit@empty_a).reshape(2, 2, 2, 2)
    same(after[:, 0, 0, :], even)
    same(after[:, 1, 0, :], odd)
    same(after[:, :, 1, :], np.zeros((2, 2, 2)))
    bell = np.eye(2).ravel()/np.sqrt(2)
    odd_bell = K(H, I)@bell
    joint = abs(np.vdot(odd_bell, K(after[:, 1, 0, :], I)@bell))**2
    fair = 0.5*abs(np.vdot(odd_bell, K(U, I)@bell))**2
    leaked = 0.25*sum(abs(np.vdot(odd_bell, K(Vb, I)@bell))**2
                      for Vb in (U, U.conj()))
    return {"original_B1_probability": clean_number(x*x+z*z),
            "original_B1_and_H_Bell": clean_number(joint),
            "identical_pulse_both_sectors_B1_and_H_Bell": 0.0,
            "fair_coin_unmodified_U_B1_and_H_Bell": clean_number(fair),
            "coherent_memory_copied_out_B1_and_H_Bell": clean_number(leaked)}


def center_test():
    # Spinor (-I) is only a common sign. The raw U(2) and SU(3) targets instead
    # assign different physical control states to representatives of one channel.
    plus = np.ones(2)/np.sqrt(2)
    states = []
    for k in range(3):
        phase = np.exp(2j*np.pi*k/3)
        states.append(np.array([phase, phase.conjugate()])/np.sqrt(2))
    avg = sum(np.outer(v, v.conj()) for v in states)/3
    same(avg, I/2)
    return {"SU2_center_X_plus": [1.0, 1.0],
            "U2_raw_center_I_iI_X_plus": [1.0, 0.0],
            "SU3_center_X_plus": [clean_number(abs(np.vdot(plus,v))**2) for v in states],
            "SU3_center_worst_case_half_trace_error_minimax": 0.5}


def main():
    F, zero_b = birth_join()
    pulses = {name: pulse_test(F, zero_b, args) for name, args in DATA["quaternion_tests"].items()}
    assert pulses["all_axes"]["original_B1_and_H_Bell"] == 0.5
    assert pulses["all_axes"]["fair_coin_unmodified_U_B1_and_H_Bell"] == 0.25
    assert pulses["pi_z"]["original_B1_probability"] == 1.0
    basis = (I-1j*X)/np.sqrt(2)
    changed = basis@basis.T
    actual = -1j*Z
    same(changed@actual.conj()@changed.conj().T, actual)
    return {"wrong_second_frame_pi_z_original_B1_rate": 0.0, "raw_siblings_opposite_probability": 1, "ready_join_success": 1,
            "pulses": pulses, "global_representatives": center_test()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    result = main()
    wire = json.dumps(result, indent=2)+"\n"
    path = HERE/"results.json"
    if checking:
        if result != json.loads(path.read_text(encoding="utf8")):
            raise SystemExit("results.json differs from recomputation")
        print("2185 OK", hashlib.sha256(wire.encode()).hexdigest()[:12])
    else:
        path.write_text(wire, encoding="utf8")
