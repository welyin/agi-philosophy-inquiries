"""A recording route can jump while its coherent yes/no question stays continuous."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

I = np.eye(2)
X = I[::-1]
Z = np.diag([1., -1.])
Y = np.array([[0, -1j], [1j, 0]])
SWAP = np.eye(4)[[0, 2, 1, 3]]
C = np.eye(4)[[0, 3, 2, 1]]  # second bit controls the first bit
CZ = np.diag([1, 1, 1, -1])
flag = np.kron(I, Z)
one = (np.eye(4)-flag)/2


def rot(axis, angle):
    return np.cos(angle)*I-1j*np.sin(angle)*axis


def route(s, extra):
    u = np.kron(I, rot(Y, s)) @ C
    return CZ @ u if extra else u


def ask(s, extra):
    u = route(s, extra)
    return u.conj().T @ flag @ u


def panel():
    states = [np.array([1, 0]), np.array([0, 1]), np.array([1, 1])/np.sqrt(2),
              np.array([1, 1j])/np.sqrt(2)]
    vectors = [np.kron(a, b) for a, b in itertools.product(states, repeat=2)]
    # Tensor products of the four unit vectors provide a complete real frame.
    paulis = [np.kron(a, b)/2 for a, b in itertools.product((I, X, Y, Z), repeat=2)]
    a = np.array([[np.vdot(v, p @ v).real for p in paulis] for v in vectors])
    return vectors, paulis, a


def run():
    vectors, paulis, a = panel()
    assert np.linalg.matrix_rank(a) == 16
    for s in [0., .17, .27, .46, .83]:
        u = route(s, s >= .27)
        p = u.conj().T @ one @ u
        values = np.array([np.vdot(v, p @ v).real for v in vectors])
        recovered = sum(x*w for x, w in zip(np.linalg.solve(a, values), paulis))
        np.testing.assert_allclose(p, recovered, atol=2e-14)
        np.testing.assert_allclose(ask(s, True), ask(s, False), atol=2e-14)
        # Tape the two binary questions back-to-back. Undo the Clifford
        # correlation and redirect the result to the data, keeping work intact.
        raw = ask(s, True) @ ask(0., False)
        out = SWAP @ C @ raw @ C @ SWAP
        goal = np.kron(rot(Y, -2*s), I)
        np.testing.assert_allclose(out, goal, atol=2e-14)
    jump = np.linalg.norm(route(.27, True)-route(.27, False), 2)
    assert jump > 1.9
    small = 1e-7
    smooth = np.linalg.norm(ask(.27+small, True)-ask(.27-small, False), 2)
    assert smooth <= 4.1*small
    return dict(round=2684, verified_settings=5, tested_joint_input_columns=4,
                independent_panel_rank=int(np.linalg.matrix_rank(a)),
                smallest_frame_singular=round(float(np.linalg.svd(a, compute_uv=False)[-1]), 10),
                raw_route_operator_jump=round(float(jump), 8),
                coherent_question_across_jump=round(float(smooth), 10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("results.json")
    result = run()
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(2684, hashlib.sha256(path.read_bytes()).hexdigest()[:12], result)
