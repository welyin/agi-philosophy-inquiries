"""Physical 53 router twice, including the archived activity flag and blank spare."""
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
from seed_orientation_join import J, scatter_write_unscatter
from quantum_recursive_ports import ENCODE, apply_axes

I = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])
Y = -1j*J
HAD = (X+Z)/np.sqrt(2)
K = np.kron
ZERO = np.array([[1.], [0.]])
CNOT = np.eye(4)[[0, 1, 3, 2]]
CZ = np.diag([1., 1., 1., -1.])
SWAP = np.eye(4)[[0, 2, 1, 3]]
CJ = CZ@CNOT
BELL = np.eye(2).ravel()/np.sqrt(2)
BELL_Z = K(Z, I)@BELL


def same(left, right):
    if not np.allclose(left, right, atol=1e-12, rtol=0):
        raise AssertionError(float(np.max(np.abs(left-right))))


def on(gate, axes, n):
    basis = np.eye(2**n).reshape((2,)*n+(2**n,))
    return apply_axes(basis, gate, axes).reshape(2**n, 2**n)


def physical_join():
    seed = np.zeros((2, 4, 4, 2, 8))
    seed[0, :, 0, :, :] = np.eye(8).reshape(4, 2, 8)
    out = scatter_write_unscatter(seed)
    short = out[0, :, 0, :, :].reshape(8, 8)
    same(short.T@short, np.eye(8))  # Includes every initial value of m.
    same(scatter_write_unscatter(out, inverse=True), seed)
    return short


def assemblies():
    gate = physical_join()
    ab = on(gate, (0, 1, 3), 5)
    ac = on(gate, (0, 2, 4), 5)
    bc = on(gate, (1, 2, 4), 5)
    star = ac@ab
    chain = on(CNOT, (3, 4), 5)@on(CZ, (3, 2), 5)@ab@bc
    clear_pages = K(np.eye(8), K(ZERO, ZERO))
    same(star@clear_pages, chain@clear_pages)
    same(chain.T@star@clear_pages, clear_pages)
    # The physical decoding of two ideal memory-X observations can be local.
    enc = star@clear_pages
    for leaf, page in [(1, 3), (2, 4)]:
        same(enc.T@on(X, (page,), 5)@enc, on(Z, (leaf,), 3))
    # Same need to act back on C even if separately checking both memory pages.
    no_c_flip = on(CNOT, (3, 4), 5)@ab@bc@clear_pages
    same(no_c_flip.T@no_c_flip, np.eye(8))
    return star, chain, clear_pages


def actual_descendants():
    first_pair = ENCODE
    second_birth = K(ENCODE, I)@first_pair
    D = K(Z,I)@CNOT@K(HAD,I)@CNOT
    decoded = on(D, (0, 2), 3)@on(D, (0, 1), 3)@second_birth
    same(decoded, K(I, K(ZERO, ZERO)))
    return second_birth, decoded


def quaternion(values):
    a, x, y, z = np.array(values)/np.linalg.norm(values)
    return a*I-1j*(x*X+y*Y+z*Z)


def pulse(p, target, U):
    frame = on(CJ, (p, target), 6)
    return frame.T@on(U, (target,), 6)@frame


def make_outputs(unitary, columns, case):
    # Axis order A,B,C,u,v,T. The original source is parked in T for both visits.
    exchange = on(SWAP, (0, 5), 6)
    forward = K(unitary, I)
    state = forward@exchange@K(columns, ZERO)
    pulses = [quaternion(q) for q in DATA["test_quaternion_a_x_y_z_two_visits"]]
    b_pulse = pulse(3, 5, pulses[0])
    c_pulse = pulse(4, 5, pulses[1])
    xor = on(CNOT, (3, 4), 6)
    if case == "wrong_coordinate":
        c_pulse = xor@c_pulse@xor
    b_correction = on(CJ.T, (1, 0), 6)
    c_correction = on(CJ.T, (2, 0), 6)
    undo_a = c_correction@b_correction
    if case == "xor_cleanup":
        compute_parity = on(CNOT, (1, 2), 6)
        undo_a = compute_parity@c_correction@compute_parity
    return_path = exchange@undo_a@forward.T@c_pulse@b_pulse
    pages = [np.eye(64)]
    if case == "relative_page_leak":
        pages = [on(np.diag([1, 0]), (4,), 6), on(np.diag([0, 1]), (4,), 6)]
    outputs = []
    for select in pages:
        all_out = (return_path@select@state).reshape(2, 2, 2, 2, 2, 2, 2)
        compact = all_out[:, :, :, 0, 0, 0, :]
        same(np.sum(abs(all_out)**2), np.sum(abs(compact)**2))
        outputs.append(compact)
    same(sum(out.reshape(8, 2).conj().T@out.reshape(8, 2) for out in outputs), I)
    return outputs


def diagnostics(outputs):
    word_prob = np.zeros((2, 2))
    joint = np.zeros((2, 2, 2))
    xx_minus_plus = 0.
    plus_projection = (np.eye(4)-K(X,X))/2
    for out in outputs:
        # Axes after supplying a Bell pair: A,B,C and its original partner R.
        raw = out/np.sqrt(2)
        branches = raw.transpose(1,2,0,3).reshape(2,2,4)
        word_prob += np.sum(abs(branches)**2, axis=-1)
        for h, bell in enumerate((BELL, BELL_Z)):
            amp = branches@bell.conj()
            joint[:, :, h] += abs(amp)**2
            if h == 0:
                bc = amp.ravel()
                xx_minus_plus += np.vdot(bc, plus_projection@bc).real
    word_plus_bell_parity = sum(joint[b,c,b^c] for b in range(2) for c in range(2))
    same(word_prob, joint.sum(axis=-1))
    return {"BC_words_00_01_10_11": np.round(word_prob.ravel(), 12).tolist(),
            "P_Bell_minus": round(float(joint[:, :, 1].sum()),12),
            "P_Bell_sign_matches_B_xor_C": round(float(word_plus_bell_parity),12),
            "P_Bell_plus_and_XX_BC_minus": round(float(xx_minus_plus),12),
            "classical_joint_word_then_Bell_plus_minus": np.round(
                joint.reshape(4,2),12).tolist()}


def run():
    star, chain, blank = assemblies()
    birth, decoded = actual_descendants()
    raw = (star@blank@birth).reshape(8,2,2,2)
    same(np.sum(raw[:,1,1,:]**2)/2, 1)
    result = {case: diagnostics(make_outputs(star, blank@decoded, case))
              for case in DATA["comparison"]}
    same(make_outputs(star, blank@decoded, "canonical")[0],
         make_outputs(chain, blank@decoded, "canonical")[0])
    assert result["canonical"]["P_Bell_sign_matches_B_xor_C"] == 1.
    assert result["wrong_coordinate"]["P_Bell_sign_matches_B_xor_C"] == .5
    assert result["canonical"]["P_Bell_plus_and_XX_BC_minus"] == .5
    assert result["xor_cleanup"]["P_Bell_plus_and_XX_BC_minus"] == 0.
    assert result["canonical"]["classical_joint_word_then_Bell_plus_minus"] == (
        result["xor_cleanup"]["classical_joint_word_then_Bell_plus_minus"])
    return {"descendant_initial_orientation": {"AB_AC": [1,1], "AB_BC": [1,0]},
            "join_input_columns_verified": 8, "clean_coherent_memory_bits": 2,
            "tests": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    result = run()
    wire = json.dumps(result, indent=2)+"\n"
    path = HERE/"results.json"
    if checking:
        if result != json.loads(path.read_text(encoding="utf8")):
            raise SystemExit("results.json differs from calculation")
        print("2186 OK", hashlib.sha256(wire.encode()).hexdigest()[:12])
    else:
        path.write_text(wire, encoding="utf8")
