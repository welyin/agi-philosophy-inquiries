"""Round 2667. All unitary gates in the five-site example are site exchanges."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

eye = np.eye(32, dtype=complex)
code = eye[:, [5, 9, 6, 10]]  # A0B0, A0B1, A1B0, A1B1; site 4 empty
pi = np.pi


def hop(a, b, t):
    u = eye.copy()
    for j in range(32):
        if ((j >> a) ^ (j >> b)) & 1:
            u[j, j] = np.cos(t)
            u[j ^ (1 << a) ^ (1 << b), j] = -1j * np.sin(t)
    return u


def via(a, b, c, t):
    return hop(a, c, pi/2) @ hop(c, b, t) @ hop(a, c, -pi/2)


def controlled(a, b, c, t):
    return via(a, b, 4, t/2) @ via(a, b, c, -t/2)


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2e-13, rtol=0)


def run():
    # Check all four columns, including leakage and the conditional phase.
    for t in [0.1, -0.53, pi/2, pi]:
        gate = np.eye(4)
        gate[2:, 2:] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
        close(controlled(2, 3, 1, t) @ code, code @ gate)

    alpha = np.arcsin(np.sqrt(0.3))
    birth = controlled(2, 3, 1, pi/2) @ via(0, 1, 4, alpha)
    mother = birth @ code[:, 0]
    close(mother, code @ [np.sqrt(.7), 0, 0, np.sqrt(.3)])
    close(birth.conj().T @ mother, code[:, 0])

    # Independent B settings chosen after preparing the same mother.
    settings = [eye, via(2, 3, 4, -pi/4), hop(2, 3, pi/4)]
    props = []
    for k, u in enumerate(settings):
        branches = (code.conj().T @ u @ mother).reshape(2, 2)
        close(branches @ branches.conj().T, np.diag([.7, .3]))
        props.append(np.sum(abs(branches)**2, axis=0).round(10).tolist())
        if k == 1:
            # Conditional correction with two calibrated rotations generating iZ.
            undo = via(0, 1, 4, -alpha)
            iz = via(0, 1, 4, pi/2) @ hop(0, 1, pi/2)
            for label in range(2):
                state = code[:, label::2] @ branches[:, label]
                corrected = undo @ (iz if label else eye) @ state
                close(abs(corrected)**2, abs(code[:, label])**2 / 2)
        if k == 2:
            close(branches[1, 0] / branches[0, 0], -1j*np.sqrt(3/7))

    # Product outcomes from the same three physical settings, with spare restored.
    products = []
    for a in [eye, via(0, 1, 4, -pi/4), hop(0, 1, pi/4)]:
        for b in settings:
            for row in code.conj().T @ a @ b @ code:
                products.append(np.outer(row.conj(), row).flatten())
    rank = int(np.linalg.matrix_rank(products))
    assert rank == 16

    # General finite, mixed subensemble formula on a rank-deficient target.
    rng = np.random.default_rng(2667)
    z = rng.normal(size=(10, 3)) + 1j*rng.normal(size=(10, 3))
    q, _ = np.linalg.qr(z)
    root = np.diag(np.sqrt([.6, .3, .1, 0]))
    inv = np.linalg.pinv(root)
    effects = []
    for block in np.split(q, 5):
        member = root @ np.pad(block.conj().T @ block, ((0, 1), (0, 1))) @ root
        effect = (inv @ member @ inv).T
        if not effects:
            effect[3, 3] = 1
        close(root @ effect.T @ root, member)
        assert np.linalg.eigvalsh(effect).min() >= -2e-13
        effects.append(effect)
    close(sum(effects), np.eye(4))
    return dict(round=2667, tested_control_angles=4, tolerance=2e-13,
                partner_probabilities_Z_X_Y=props, feedback_success=1,
                joint_effect_rank=rank, rank_deficient_ensemble_outcomes=len(effects))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = run()
    path = Path(__file__).with_name("results.json")
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("2667", hashlib.sha256(path.read_bytes()).hexdigest()[:12])
