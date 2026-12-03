"""One excitation, six positive pulses, three noncommuting rate filters."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


J = np.array([[0., -1.], [1., 0.]])
GOOD = np.diag([1., 1.] + [0.]*6)


def rounded(x):
    return 0. if abs(x) < 1e-10 else round(float(x), 10)


def same(x, y):
    assert np.linalg.norm(x-y) < 1e-10


def projectors():
    a = np.array([1., 0., 1.])
    c = np.array([0., 1., 1.])
    planes = [np.outer(a, a)/2, np.diag([1., 1., 0.]), np.outer(c, c)/2]
    for x, y in itertools.combinations(planes, 2):
        assert np.linalg.norm(x @ y - y @ x) > .1
    full = []
    for p in planes:
        mat = np.eye(4)
        mat[1:, 1:] = p
        full.append(mat)
    return full


def real_exchange(good, residual_rate, time):
    block = np.kron(good + residual_rate*(np.eye(4)-good), J)
    matrix = time*np.kron(np.array([[0., 1.], [1., 0.]]), block)
    first_term = np.eye(16)
    terms = first_term.copy()
    for k in range(1, 61):
        first_term = first_term @ matrix / k
        terms += first_term
    same(first_term, np.zeros_like(first_term))
    same(terms.T @ terms, np.eye(16))
    return terms


def run_chain(rate, order, time_error=0.):
    # Track all original columns with disjoint fresh, empty rails.
    columns = np.zeros((7, 8, 8))
    columns[0] = np.eye(8)
    checks = projectors()
    for step in range(6):
        op = real_exchange(checks[order[step//2]], rate, math.pi/2+time_error)
        pair = columns[step:step+2].reshape(16, 8)
        pair[:] = op @ pair
    full = columns.reshape(56, 8)
    same(full.T @ full, np.eye(8))
    return columns


def estimate(rate):
    filters = []
    for p in projectors():
        mat = p+math.sin(rate*math.pi/2)**2*(np.eye(4)-p)
        filters.append(np.kron(mat, np.eye(2)))
    loss_sum = sum(np.eye(8)-d for d in filters)
    gap = np.linalg.eigvalsh(loss_sum[2:, 2:])[0]
    cycle = filters[2] @ filters[1] @ filters[0]
    norm = np.linalg.norm(cycle-GOOD, 2)
    limit = math.sqrt(1-gap/6)
    assert norm <= limit < 1.
    same(run_chain(rate, (0, 1, 2))[6], -cycle)
    return [rounded(rate), rounded(gap), rounded(norm), rounded(limit)]


def verify():
    orders = {}
    for order in itertools.permutations(range(3)):
        terminal = run_chain(2., order)[6]
        key = "".join("ABC"[i] for i in order)
        orders[key] = rounded(np.linalg.norm(terminal+GOOD, 2))
    assert orders["ABC"] == orders["CBA"] == 0.
    assert min(orders[k] for k in ["ACB", "BCA", "BAC", "CAB"]) > 0.
    # A labelled spectator with three components, one common initial word.
    data = np.arange(1., 25.).reshape(8, 3)
    data /= np.linalg.norm(data)
    result = run_chain(2., (0, 1, 2)) @ data
    same(result[6], -GOOD @ data)
    weights = np.sum(result**2, axis=(1,2))
    same(weights.sum(), 1.)
    epsilon = 0.0002
    changed = run_chain(2., (0, 1, 2), epsilon)[6] @ data
    absolute_error = np.linalg.norm(changed - result[6])
    conditional = np.linalg.norm(changed/np.linalg.norm(changed)
                                 - result[6]/np.linalg.norm(result[6]))
    assert absolute_error < 12*epsilon
    upper = 24*epsilon/np.linalg.norm(result[6])
    assert conditional < upper
    return dict(error_norm_by_application_order=orders,
                rate_gap_contraction_upper=[estimate(r) for r in (2., 1.75, 1.1)],
                word_weights_with_spectator=list(map(rounded, weights)),
                time_error_per_gate=epsilon,
                absolute_vector_error=rounded(absolute_error),
                conditional_vector_error=rounded(conditional),
                conditional_error_upper=rounded(upper))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(verify(), indent=2, allow_nan=False)+"\n").encode("utf-8")
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert path.read_bytes() == data
    else:
        path.write_bytes(data)
        print(data.decode("utf-8"))
    print("2674 independent PASS", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
