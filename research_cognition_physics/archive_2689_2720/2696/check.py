"""Alternating two projectors on a single unknown transfer, including clean cancellation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


I = np.eye(2, dtype=complex)
X = I[::-1]
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1., -1.])
BASIS = np.array([I, 1j*X, 1j*Y, 1j*Z])
READY = np.eye(8, dtype=complex)[:, :2]


def rotation(c):
    s = np.sqrt(max(0, 1-c*c))
    return np.array([[c, -s], [s, c]])


def setup(u, v, t):
    select = np.zeros((4, 4), complex)
    select[:2, :2], select[2:, 2:] = u, v
    address = np.kron(rotation(np.sqrt(1-t)), I)
    return np.kron(rotation(1/np.sqrt(2)), address.T @ select @ address)


def split(operator):
    yes = operator.copy()
    yes[2:] = 0
    return yes, operator - yes


def probability(kraus):
    return float(np.linalg.norm(kraus)**2 / 2)


def check_output(observed, ideal, partner):
    scalar = np.trace(ideal.conj().T @ observed)/2
    residual = np.linalg.norm(observed - scalar * ideal)
    assert residual < 1e-12
    assert np.linalg.norm(observed @ partner - scalar * ideal @ partner) < 1e-12
    return float(residual)


def check_tree(signal, start, target, first_probability, rounds, partner):
    success, failure = split(signal @ start)
    error = check_output(success, target, partner)
    np.testing.assert_allclose(probability(success), first_probability, atol=2e-13)
    failed = [failure]
    q = 2 * first_probability * (1 - first_probability)
    checked = 1
    for n in range(1, rounds + 1):
        more = []
        for old_branch in failed:
            for tested in split(signal.conj().T @ old_branch):
                accepted, pending = split(signal @ tested)
                error = max(error, check_output(accepted, target, partner))
                more.append(pending)
                checked += 1
        failed = more
        tail = sum(probability(k) for k in failed)
        np.testing.assert_allclose(tail, (1-first_probability)*(1-q)**n, atol=3e-13)
    return failed, checked, error


def check():
    rng = np.random.default_rng(2696)
    n_cases = 10
    checks = 0
    error = 0.
    for _ in range(n_cases):
        mats = []
        for side in range(2):
            angle = rng.uniform(.1, .8)
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            mats.append(np.einsum("a,aij->ij", np.r_[np.cos(angle), axis*np.sin(angle)], BASIS))
        u, v = mats
        t = rng.uniform(.1, .9)
        signal = setup(u, v, t)
        weighted = (1-t)*u+t*v
        p = float(np.linalg.norm(weighted)**2/4)  # used for verification only
        target = READY @ (weighted / np.sqrt(2*p))
        partner = rng.normal(size=(2, 3))+1j*rng.normal(size=(2, 3))
        partner /= np.linalg.norm(partner)
        pending, count, err = check_tree(signal, READY, target, p, 5, partner)
        error = max(error, err)
        checks += count
        # The same stop decision can still be reversed on every nonzero
        # failed record. Use one late record, preserving its scalar phase.
        late = pending[-1]/np.sqrt(probability(pending[-1]))
        _, count, err = check_tree(signal.conj().T, late, READY, 1-p, 3, partner)
        error = max(error, err)
        checks += count
    n = 32
    # Standalone M and -M are identical channels. The corresponding
    # coherently bypassed gates have orthogonal normalized Choi vectors.
    theta = .41
    m = np.diag(np.exp(1j*np.array([theta,-theta])/2))
    control = [np.block([[I, np.zeros_like(I)], [np.zeros_like(I), sign*m]]) for sign in (1,-1)]
    overlap = abs(np.trace(control[0].conj().T @ control[1]))/4
    assert overlap < 1e-14
    return {"round": 2696, "seed": 2696, "case_count": n_cases,
            "full_accepted_branch_checks": checks, "partner_dimension": 3,
            "full_isometry_error_12dp": round(error, 12),
            "mean_forward_module_count_uniform_bound": 9,
            "mean_cancel_module_count_uniform_bound": 3,
            "max_pending_probability_after_65_calls": round((7/8)*(25/32)**n, 12),
            "controlled_sign_choi_overlap": round(float(overlap), 12)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = check()
    path = Path(__file__).with_name("results.json")
    if parser.parse_args().check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")
    print("2696 PASS", hashlib.sha256(path.read_bytes()).hexdigest()[:12])
