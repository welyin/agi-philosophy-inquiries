"""Independent Bloch-channel and finite-control checks for round 2714."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


OUT = Path(__file__).with_name("independent_results.json")
I = np.eye(2)
P = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
I3 = np.eye(3)
BELL = I.reshape(4) / np.sqrt(2)


def cliffords():
    group = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            d = I3[:, perm] @ np.diag(signs)
            if int(round(np.linalg.det(d))) == 1:
                group.append(d)
    return np.array(group)


def ric(q):
    u = q[0] * I + 1j * np.tensordot(q[1:], P, axes=1)
    return np.array([[np.trace(a @ u @ b @ u.conj().T).real / 2 for b in P] for a in P])


def noisy_choi(r):
    j = np.eye(4, dtype=complex)
    for i, k in itertools.product(range(3), repeat=2):
        j += r[i, k] * np.kron(P[k].T, P[i])
    return j / 4


def act(choi, state):
    # Trace-neutral channel on first qubit and arbitrary untouched second register.
    return 2 * np.einsum("iajb,irjs->arbs", choi.reshape(2, 2, 2, 2), state)


def known_gate_branch(q, old):
    m = q[0] * I + 1j * np.tensordot(q[1:], P, axes=1)
    return np.einsum("ai,irjs,bj->arbs", m, old, m.conj())


def clip_lift(p, v, cap):
    r = (2 * p - 1) / v
    a = max(1., 1 + np.trace(r))
    # Right convention from U=q0 I + i q.sigma.
    b = np.array([r[1, 2] - r[2, 1], r[2, 0] - r[0, 2], r[0, 1] - r[1, 0]])
    q = np.concatenate([[a], b])
    q /= np.linalg.norm(q)
    vector = q[1:]
    length = np.linalg.norm(vector)
    if length > cap:
        vector = vector * (cap / length)
    return np.concatenate([[np.sqrt(1 - vector @ vector)], vector])


def global_frames(rng, rotations):
    flat = rotations.reshape(24, 9)
    rows = {}
    for v in (0.125, 0.5, 0.875, 0.99):
        inside = (1 + v) / 2
        eps = (1 - inside) / (6 * np.sqrt(3) * inside)
        resolution = int(np.ceil(8 * np.sqrt(2) / eps))
        least_bump = 1.
        greatest_error = 0.
        for _ in range(28):
            absolute = rng.normal(size=4)
            absolute /= np.linalg.norm(absolute)
            if absolute[0] > 0:
                absolute *= -1
            target = ric(absolute)
            # This label exists in the finite declared dictionary. All other active
            # labels give the same barycentre; only the coverage witness is needed here.
            a = np.rint(resolution * absolute)
            witness = ric(a / np.linalg.norm(a))
            jump = np.linalg.norm(target - witness)
            bump = max(0., 1 - jump / eps)
            least_bump = min(least_bump, bump)
            assert bump >= 0.5 - 1e-10
            diff = witness.T @ target - I3
            weights = (1 + (3 * inside / (1 - inside)) * (flat @ diff.reshape(9))) / 24
            assert min(weights) >= 1 / 48 - 1e-12
            local = inside * witness + (1 - inside) * witness @ np.tensordot(weights, rotations, axes=1)
            final = (v / inside) * local
            greatest_error = max(greatest_error, np.linalg.norm(final - v * target))
            # Relative reconstruction at arbitrarily rotated anchors; convention +i sigma.
            relvec = rng.normal(size=3)
            relvec *= 0.49 / np.linalg.norm(relvec)
            rel = np.r_[np.sqrt(1 - relvec @ relvec), relvec]
            other = target @ ric(rel)
            t = rng.uniform()
            direct = (1 - t) * np.array([1., 0., 0., 0.]) + t * rel
            direct /= np.linalg.norm(direct)
            observed = target.T @ other
            x = np.r_[max(1., 1 + np.trace(observed)), observed[1, 2] - observed[2, 1],
                      observed[2, 0] - observed[0, 2], observed[0, 1] - observed[1, 0]]
            x /= np.linalg.norm(x)
            x = (1 - t) * np.array([1., 0., 0., 0.]) + t * x
            x /= np.linalg.norm(x)
            greatest_error = max(greatest_error, np.max(np.abs(target @ ric(x) - target @ ric(direct))))
        assert greatest_error < 2e-12
        rows[str(v)] = {"declared_integer_grid_resolution": resolution, "random_absolute_frames": 28,
                         "least_sampled_cover_bump": round(float(least_bump), 9)}
    return rows


def check():
    rng = np.random.default_rng(9132714)
    rotations = cliffords()
    assert rotations.shape == (24, 3, 3)
    flat = rotations.reshape(24, 9)
    assert np.array_equal(flat.sum(axis=0), np.zeros(9))
    assert np.array_equal(flat.T @ flat, 8 * np.eye(9))
    j_group = np.array([noisy_choi(o) for o in rotations])
    bounds = {}
    errors = []
    for v in (1 / 8, 1 / 2, 7 / 8, 0.99):
        cap = min(0.12, (1 - v) / (12 * np.sqrt(6) * v))
        minweight = 1.
        for case in range(96):
            sources = []
            for _ in range(2):
                vec = rng.normal(size=3)
                vec *= cap * rng.uniform(0.3, 1.) / np.linalg.norm(vec)
                q = np.concatenate([[np.sqrt(1 - vec @ vec)], vec])
                p = (1 + v * ric(q)) / 2
                recovered = clip_lift(p, v, cap)
                errors.append(np.max(np.abs(q - recovered)))
                sources.append(recovered)
            alpha = case / 95
            m = (1 - alpha) * sources[0] + alpha * sources[1]
            m /= np.linalg.norm(m)
            if case % 2:
                m[0] += 1
                m /= np.linalg.norm(m)
            r = ric(m)
            weights = (1 + (3 * v / (1 - v)) * (flat @ (r - I3).reshape(9))) / 24
            minweight = min(minweight, min(weights))
            errors += [abs(weights.sum() - 1), np.max(np.abs(v * I3 + (1 - v) * np.tensordot(weights, rotations, axes=1) - v * r))]
            raw = rng.normal(size=(2, 5)) + 1j * rng.normal(size=(2, 5))
            raw /= np.linalg.norm(raw)
            old = np.einsum("ir,js->irjs", raw, raw.conj())
            mixed = v * noisy_choi(I3) + (1 - v) * np.tensordot(weights, j_group, axes=1)
            expected = v * known_gate_branch(m, old) + (1 - v) * np.einsum("ab,rs->arbs", I / 2, np.einsum("iris->rs", old))
            errors.append(np.max(np.abs(act(mixed, old) - expected)))
            noise = rng.uniform(size=(3, 3))
            off = clip_lift(noise, v, cap)
            assert np.linalg.norm(off[1:]) <= cap + 1e-13
            assert np.all((1 + (3 * v / (1 - v)) * (flat @ (ric(off) - I3).reshape(9))) / 24 >= 1 / 48 - 1e-13)
        assert minweight >= 1 / 48 - 1e-13
        partial = noisy_choi(v * I3).reshape(2, 2, 2, 2).swapaxes(1, 3).reshape(4, 4)
        lowest = np.linalg.eigvalsh(partial)[0]
        errors.append(abs(lowest - (1 - 3 * v) / 4))
        bounds[str(v)] = {"cap_sin": round(float(cap), 10), "sample_min_conditional_weight": round(float(minweight), 10),
                          "bell_partial_transpose_min": round(float(lowest), 10)}
    # Exact four-point rational Bernoulli polynomial, including a two-toss Bernstein residual.
    f = lambda x: Fraction(1, 3) + x * (1 - x) / 4
    for x in (Fraction(1, 7), Fraction(1, 2), Fraction(5, 6)):
        f0, f1, f2 = f(Fraction(0)), f(Fraction(1, 2)), f(Fraction(1))
        bern = (1 - x) ** 2 * f0 + 2 * x * (1 - x) * f1 + x ** 2 * f2
        nxt = 2 * f(x) - bern
        assert 0 < nxt < 1 and (bern + nxt) / 2 == f(x)
    assert max(errors) < 2e-12, max(errors)
    return {"round": 2714, "fixed_known_rotations": 24, "exact_integer_covariance_diagonal": 8,
            "two_source_settings_per_visibility": 96, "accepted_channel_and_partner_errors": "<2e-12",
            "visibility_cross_checks": bounds, "finite_global_frames": global_frames(rng, rotations),
            "bernstein_tail_after_k_stages": "2^(-k)"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = json.dumps(check(), indent=2) + "\n"
    if args.check:
        assert OUT.read_text(encoding="utf8") == output
    else:
        OUT.write_text(output, encoding="utf8")
    print(hashlib.sha256(output.encode()).hexdigest()[:12])
