"""Angle-free echo test, memory counterexample, and physical inverse."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


I = np.eye(2)
X = I[::-1].copy()
Z = np.diag([1., -1.])
Y = 1j*X@Z
PLUS = np.array([1., 1.])/math.sqrt(2)
MINUS = Z @ PLUS
SINGLET = np.array([0., 1., -1., 0.])/math.sqrt(2)


def check(a, b):
    assert np.linalg.norm(a-b) < 1e-10


def show(x):
    return 0. if abs(x) < 1e-10 else round(float(x), 9)


def rotate(axis, t):
    return math.cos(t)*I - 1j*math.sin(t)*axis


def test(matrices):
    check(sum(k.conj().T @ k for k in matrices), I)
    ideal_weight = sum(abs(SINGLET @ np.kron(a,b) @ SINGLET)**2
                       for a in matrices for b in matrices)
    wrong_axis = sum(abs(MINUS @ k @ PLUS)**2 for k in matrices)
    stacked = np.column_stack([k.ravel() for k in matrices]) / math.sqrt(2)
    density = stacked @ stacked.conj().T
    purity = np.linalg.norm(density)**2
    output = sum(k @ k.conj().T for k in matrices)/2
    shift = np.array([np.trace(axis @ output) for axis in (X, Y, Z)])
    check(purity-ideal_weight, np.linalg.norm(shift)**2/2)
    result = {"singlet_pass": show(ideal_weight), "wrong_axis": show(wrong_axis),
              "gram_purity": show(purity)}
    if ideal_weight > .5 + 1e-9:
        _, _, vh = np.linalg.svd(stacked, full_matrices=False)
        # Principal column is obtained by an actual unitary change of
        # coordinates among the environment coefficients.
        reference = vh[0, :]
        largest = sum(a*entry.conjugate() for a, entry in zip(matrices, reference))
        u, _, w = np.linalg.svd(largest)
        unitary = u @ w
        basis = np.column_stack((PLUS, MINUS))
        diagonal = np.diag(basis.T @ unitary @ basis)
        clean = basis @ np.diag(np.exp(1j*np.angle(diagonal))) @ basis.T
        err = np.linalg.norm(np.vstack(matrices) - np.kron(reference[:, None], clean), 2)
        offset = 1-math.sqrt(min(1., 2*ideal_weight-1))
        upper = math.sqrt(2*offset) + math.sqrt(2)*(math.sqrt(wrong_axis)+offset)
        assert err <= upper + 1e-8
        result["actual_full_error"] = show(err)
        result["full_bound"] = 0. if upper < 1e-7 else show(upper)
    return result


def correlated():
    u = rotate(X, math.pi/4)
    v = rotate(X, -math.pi/4)
    independent = test([u/math.sqrt(2), v/math.sqrt(2)])
    shared = sum(abs(SINGLET @ np.kron(t,t) @ SINGLET)**2 for t in (u,v))/2
    check(shared, 1.)
    check(independent["singlet_pass"], .5)
    return dict(independent=independent, synchronized_pass=show(shared))


def reset():
    theta = 0.37
    # Arbitrary dynamics on the unused subspace and an unknown common phase.
    left = np.exp(0.92j)*rotate(X, theta)
    right = rotate(Y, 0.6)
    block = np.block([[left, np.zeros((2, 2))], [np.zeros((2, 2)), right]])
    total = np.kron(rotate(Y, 0.81), I) @ block
    # Use a determinant-one representative of Z and its inverse.
    turn = np.kron(I, -1j*Z)
    embed = np.eye(4)[:, :2]
    result = total.conj().T @ turn @ total @ turn.conj().T @ embed
    check(result, embed @ rotate(X, -2*theta))
    rows = [total[:2,:2], total[2:,:2]]
    free = test(rows)
    check(free["singlet_pass"], 1.)
    check(free["wrong_axis"], 0.)
    return free


def damping(gamma):
    decay = np.array([[0., math.sqrt(gamma)], [0., 0.]])
    gain = np.diag([1., math.sqrt(1-gamma)])
    rotation = rotate(Y, .013) @ rotate(X, .42)
    case = test([gain@rotation, decay@rotation])
    check(case["singlet_pass"], 1-gamma)
    return case


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = dict(clean_and_inverse=reset(), jitter=correlated(),
                   noisy_off_axis=[damping(g) for g in (.0001, .01, .12)])
    data = (json.dumps(results, indent=2, allow_nan=False)+"\n").encode("utf-8")
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert path.read_bytes() == data
    else:
        path.write_bytes(data)
        print(data.decode("utf-8"))
    print("2680 independent PASS", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
