"""Bell failure on a single six-state job and an actual five-hole/single-root program."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


D = 6
EYE = np.eye(D, dtype=complex)


def rnd(x):
    return round(float(np.real(x)), 10) or 0.


def check(m, imaginary_sign):
    active = np.arange(D) < m
    phase = np.where(active, 1., imaginary_sign*1j)
    g = np.diag(phase)
    # Hole_j means the increasing-order five constituent pieces missing j.
    orientation = (-1.)**np.arange(D)
    bell = np.diag(orientation)/np.sqrt(D)
    program = np.diag(orientation*phase)/np.sqrt(D)
    input_map = np.einsum("xt,ho->xhot", EYE, program)
    port_output = np.einsum("xh,xhot->ot", bell.conj(), input_map)
    assert np.allclose(port_output, g/D)
    fail = input_map - np.einsum("xh,ot->xhot", bell, port_output)
    matrix = fail.reshape(-1, D)
    residual_norm = 1-1/D**2
    assert np.allclose(matrix.conj().T @ matrix, residual_norm*EYE)
    # Actual count in the input, the five sorted constituents, and the single output.
    a = active.astype(int)
    total = a[:, None, None] + m-a[None, :, None] + a[None, None, :]
    for t in range(D):
        assert np.linalg.norm(fail[:, :, :, t][total != m+a[t]]) < 1e-12
    # Fail on an arbitrary pure business, leave only the actual seventh piece.
    psi = np.array([1, 1j, -2, .5, -.4j, .3])
    psi /= np.linalg.norm(psi)
    chosen = np.einsum("xhot,t->xho", fail, psi).reshape(D*D, D)
    out = chosen.T @ chosen.conj()/residual_norm
    rho = np.outer(psi, psi.conj())
    assert np.allclose(out, g @ (D*EYE-rho) @ g.conj().T/(D**2-1))
    # A complete, separately calibrated Weyl-Bell readout and known correction.
    shift = np.roll(EYE, 1, axis=0)
    phase_clock = np.diag(np.exp(2j*np.pi*np.arange(D)/D))
    branches = {}
    for i in range(D):
        for j in range(D):
            basis = np.linalg.matrix_power(shift, i) @ np.linalg.matrix_power(phase_clock, j)
            checked_bell = basis @ bell
            correction_input = D*np.einsum("xh,xhot->ot", checked_bell.conj(), input_map)
            assert np.allclose(correction_input.conj().T @ correction_input, EYE)
            if (i,j)!=(0,0):
                branches[i,j] = correction_input
    scores = []
    for grouper in (lambda i,j: 0, lambda i,j: i, lambda i,j:(i,j)):
        groups = {}
        for (i,j), error in branches.items():
            groups.setdefault(grouper(i,j), []).append(error)
        score = 0.
        for members in groups.values():
            correction = g @ members[0].conj().T
            for member in members:
                score += abs(np.trace(g.conj().T @ correction @ member)/D)**2 / (D**2-1)
        assert np.isclose(score, len(groups)/(D**2-1))
        scores.append(rnd(score))
    return {"rank_W":m,"phase_W":1,"phase_F_imaginary_sign":imaginary_sign,
            "true_ready_Bell_success":rnd(1/D**2),
            "true_ready_Bell_failure":rnd(residual_norm),
            "failure_W_count_for_F_then_W":[m,m+1],
            "balanced_cross_sector_partner_after_orthogonal_failure_record":0.5,
            "full_ready_attempt_optimistic_partner_bound":rnd(1-residual_norm/2),
            "all_six_unknown_output_only_or_six_shift_flags_or_all_failure_labels":scores}


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    rows = [check(m,s) for m in (2,3) for s in (-1,1)]
    doc = {"round":2578,"dimension":D,"kind":"conditional finite-material predictions",
           "settings":rows}
    raw = (json.dumps(doc, indent=2)+"\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if ap.parse_args().check:
        if path.read_bytes()!=raw:
            raise SystemExit("independent 2578 results mismatch")
    else:
        path.write_bytes(raw)
    print("2578 independent", hashlib.sha256(raw).hexdigest()[:12])
