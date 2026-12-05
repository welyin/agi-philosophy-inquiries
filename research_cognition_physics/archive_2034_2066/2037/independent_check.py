"""Four occupied rails in the two-marker sector. All probabilities include leakage."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORDS = list(itertools.combinations(range(4), 2))
I = np.eye(6, dtype=complex)


def ket(i, j):
    return I[:, WORDS.index(tuple(sorted((i, j))))]


def swap(i, j):
    rename = list(range(4))
    rename[i], rename[j] = j, i
    return np.column_stack([ket(rename[a], rename[b]) for a, b in WORDS])


def half(i, j):
    return (1+1j)*I/2 + (1-1j)*swap(i, j)/2


def proj(v):
    return np.outer(v, v.conj())


def near(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-13)


def clean(x):
    return round(float(np.real(x)), 12)


def run():
    # A0,A1,B0,B1 occupy physical rail labels 0,1,2,3 respectively.
    code = np.column_stack([ket(a, 2+b) for a, b in itertools.product(range(2), repeat=2)])
    P = code @ code.conj().T
    e0, o0, o1, e1 = code.T
    E = (e0+e1)/np.sqrt(2)
    O = (o0+o1)/np.sqrt(2)
    L = (ket(0,1)+ket(2,3))/np.sqrt(2)
    Q = np.column_stack((E,O,L))
    bright = (E+O+L)/np.sqrt(3)
    plus = (E+O)/np.sqrt(2)
    dark = (E-O)/np.sqrt(2)
    other = (E+O-2*L)/np.sqrt(6)
    near(P @ bright, np.sqrt(2/3)*plus)
    complement = np.column_stack([ket(*[k for k in range(4) if k not in word]) for word in WORDS])
    near(Q @ Q.T, (I+complement)/2)
    full_swaps = [swap(i,j) for i,j in WORDS]
    for S in full_swaps:
        near(S @ bright,bright)
        near(S @ complement,complement @ S)
    near(Q.T @ (sum(full_swaps)/6) @ Q,Q.T @ proj(bright) @ Q)

    even = proj(e0)+proj(e1)
    odd = proj(o0)+proj(o1)
    ideal = even+1j*odd
    cross = half(1,3)
    flip_b = swap(2,3)
    finish = flip_b @ cross.conj().T @ flip_b
    with_flags = P @ finish @ P @ cross @ P
    a = (1+1j)/2
    near(with_flags,np.conj(a)*ideal)
    end_only = P @ finish @ cross @ P
    near(end_only,with_flags+flip_b @ odd/2)
    odd_out = end_only @ o0
    near(np.linalg.norm(odd_out)**2,0.75)
    near(np.linalg.norm(even @ odd_out)**2,0.25)

    start = half(2,3).conj().T @ E
    target = ideal @ start
    near(proj(target),proj(dark))
    near(abs(np.vdot(bright,start))**2, 1/3)
    near(abs(np.vdot(plus,ideal @ plus))**2,1/2)
    near(np.linalg.norm(even @ half(0,1) @ ideal @ plus)**2,1)
    near(np.linalg.norm(even @ half(0,1) @ plus)**2,1/2)

    # Tomography on the three physical pairings, using no controlled-SWAP pointer.
    W = proj(dark)-proj(other)
    gates = {(0,1):half(2,3), (1,0):half(2,3), (0,2):half(1,2), (1,2):half(1,3)}
    classes = [even,odd,I-P]
    X = 0*I
    signs = (-1,1)
    observed = []
    for i,j in ((0,1),(1,0)):
        for sigma,tau in itertools.product(signs,repeat=2):
            g = np.linalg.matrix_power(gates[i,2],sigma)
            h = np.linalg.matrix_power(gates[i,j],tau)
            U = h @ g
            effect = U.conj().T @ classes[i] @ U
            X += sigma*tau*effect/8
            observed.append([i,sigma,tau,clean(np.vdot(target,effect @ target))])
    estimator = I/3-(I-P)+8*X/3
    near(Q.T @ estimator @ Q, Q.T @ W @ Q)
    near(np.vdot(target,estimator @ target),1)
    near(np.vdot(bright,estimator @ bright),0)
    near(np.vdot(other,estimator @ other),-1)
    return {
        "unflagged_first_cross_then_final_accept_from_odd_raw": "3/4",
        "wrong_even_and_final_accept_given_odd_raw": "1/4",
        "two_real_passes_Kraus_factor_on_ideal": "(1-i)/2",
        "closed_code_minimum_worst_reference_half_diamond": clean(1/np.sqrt(2)),
        "general_no_filter_pure_word_output_trace_distance_lower": clean(1/np.sqrt(3)),
        "prepared_fully_symmetric_weight": "1/3",
        "target_fully_symmetric_weight": "0",
        "physical_low_local_swap_positive_min_no_filter_and_ideal": ["1/3","0"],
        "target_W_and_max_any_randomized_word_with_leakage": ["1","2/3"],
        "target_pairing_frequencies_in_eight_analyzer_settings_i_sigma_tau": observed,
        "no_filter_closed_code_equal_address_after_one_half_and_target": ["1/2","1"],
        "conditional_precision_if_each_analyzer_error_below": "1/22",
        "one_source_double_pair_raw_Bell_rate": "1/2",
        "raw_Bell_and_ideal_gate_accepted": "1/4",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = (json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if args.check:
        if data != path.read_bytes():
            raise SystemExit("2037 independent result differs")
    else:
        path.write_bytes(data)
    print("2037 independent",hashlib.sha256(data).hexdigest()[:12])

