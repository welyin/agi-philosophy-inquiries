"""A single-root supply and a reusable binary test of the two six-spin registers."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def close(a, b):
    np.testing.assert_allclose(a, b, atol=9e-13)


def kron(vectors):
    out = np.array([1.], dtype=complex)
    for x in vectors:
        out = np.kron(out, x)
    return out


def native_singlets():
    eye = np.eye(2)
    pauli = [np.array([[0,1],[1,0]]), np.array([[0,-1j],[1j,0]]), np.diag([1,-1])]
    singlet = np.array([0,1,-1,0])/sqrt(2)
    triplets = [(np.kron(axis,eye)-np.kron(eye,axis))@singlet/2 for axis in pauli]
    states = []
    for i in range(3):
        states.append(sum(kron([singlet if j==i else t for j in range(3)]) for t in triplets)/sqrt(3))
    code = np.column_stack(states)
    close(code.conj().T@code, np.eye(3))
    for i in range(3):
        exchanged = code.reshape([2]*6+[3]).swapaxes(2*i,2*i+1).reshape(64,3)
        projector = np.diag([int(i==j) for j in range(3)])
        close((code-exchanged)/2, code@projector)
    return singlet


def source_paths(singlet):
    triplet0 = np.array([0,1,1,0])/sqrt(2)
    rows = {}
    # Complementary eight-leaf words after the already registered 5/9 extraction.
    for branch in ("ss","sts","tss"):
        bras = kron([singlet if c=="s" else triplet0 for c in branch]).conj()
        projections = []
        for word in ("10010110","01101001"):
            prefix, suffix = word[:2*len(branch)], word[2*len(branch):]
            projections.append((bras[int(prefix,2)],suffix))
        close(projections[0][0], projections[1][0])
        assert projections[0][1]!=projections[1][1]
        p = F(1,2**len(branch))
        close(abs(projections[0][0])**2, float(p))
        rows[branch] = str(p)
    assert sum(F(v) for v in rows.values())==F(1,2)
    return rows


def comparator(j):
    # The physical singlet parity controls the same travelling real bit at each stop.
    ident = np.eye(9)
    flip = np.array([[0,1],[1,0]])
    pair = np.eye(3)[j]
    test = np.outer(pair,pair)
    ctrls = [np.kron(test,np.eye(3)),np.kron(np.eye(3),test)]
    initial_meter = np.kron(ident, np.array([[1.],[0.]]))
    loaded = initial_meter
    for ctrl in ctrls:
        loaded = (np.kron(ident-ctrl,np.eye(2))+np.kron(ctrl,flip)) @ loaded
    return initial_meter.T @ loaded


def run():
    branches=source_paths(native_singlets())
    d = comparator(1)@comparator(0)
    correct = np.eye(9)[[0,4,8]]
    close(d, correct.T@correct)
    omega = np.exp(2j*np.pi/3)
    fourier = omega**np.outer(np.arange(3), np.arange(3))/sqrt(3)
    bases = np.kron(fourier,fourier.conj())
    dx = bases@d@bases.conj().T
    phi = np.eye(3).reshape(-1)/sqrt(3)
    neutral = np.outer(phi,phi)
    close(d@dx,neutral)
    close(dx@d,neutral)
    phase = np.diag([1,omega,omega**2])
    v = np.kron(phase,np.eye(3))
    twist = v@phi
    classical = d/3
    swap = np.eye(9).reshape(3,3,9).swapaxes(0,1).reshape(9,9)
    close(np.trace(swap@classical),1)
    close(swap@phi,phi)
    close(np.trace(dx@classical),1/3)
    close(np.vdot(phi,dx@phi),1)
    close(np.vdot(twist,dx@twist),0)
    phase_before = dx@v@d
    close(phase_before.conj().T@phase_before, v.conj().T@neutral@v)
    phase_after = v@neutral
    close(phase_after.conj().T@phase_after, neutral)
    same_basis = np.kron(fourier, fourier)
    close(np.linalg.norm(d@same_basis.conj().T@phi)**2, 1/3)
    close(np.linalg.norm(d@bases.conj().T@phi)**2, 1)
    given = F(5,9)*F(1,2)
    # Columns are the two isolated original partners, rows are the two tested registers.
    two_purifications = np.eye(9)/3
    joint = (dx@d) @ two_purifications
    close(np.linalg.norm(joint)**2, 1/9)
    close(joint/np.linalg.norm(joint), neutral)
    delta = F(1,100)*4
    return {"round":2283, "extra_two_singlets_from_last_eight":branches,
            "two_blank_triples_plus_encoded_original_per_16":str(given),
            "equal_labels_product_material_to_true_neutral":"1/3",
            "two_independent_purified_business_inputs_pass":"1/9",
            "original_16_to_neutral_and_encoded_ancestor_if_meter_ready":str(given/3),
            "ideal_success_ranks_after_z_and_then_complementary":[3,1],
            "local_equalities_Fourier_on_neutral_and_incoherent":["1","1/3"],
            "same_U_instead_of_conjugate_Fourier_on_neutral":"1/3",
            "post_success_local_equal_retest_honest_and_phase_substitute":["1","0"],
            "one_percent_per_each_complete_comparison":{
                 "sum_four_amplitude_errors":str(delta), "true_neutral_pass_at_least":str((1-delta)**2),
                 "any_octet_false_pass_at_most":str(delta**2)}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    content=(json.dumps(run(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        if path.read_bytes()!=content:
            raise SystemExit("2283 independent data mismatch")
    else:
        path.write_bytes(content)
    print("2283 independent",sha256(content).hexdigest()[:12])
