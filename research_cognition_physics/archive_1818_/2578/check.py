"""Quantify complete-root retries and timing-induced dephasing for the six-site program."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def clean(number):
    return round(float(number), 12)


def hbits(p):
    return -(p * math.log2(p) + (1-p) * math.log1p(-p) / math.log(2))


def retry_summary(p, abort):
    second_success = 2*p*(1-p)
    checks = max(1, 1 + math.ceil(math.log(abort/(1-p))/math.log1p(-second_success)))
    tail = (1-p) * math.exp((checks-1)*math.log1p(-second_success))
    assert tail <= abort < tail / (1-second_success)
    theta = math.asin(math.sqrt(p))
    k = round(math.pi/(4*theta) - 0.5)
    pivot = np.array([math.sqrt(p), math.sqrt(1-p)])
    P = np.outer(pivot, pivot)
    Q = np.diag([1.,0.])
    # Rotate the real plane by two independently available reflections.
    grover = (2*P-np.eye(2)) @ (np.eye(2)-2*Q)
    moved = np.linalg.matrix_power(grover, k) @ pivot
    boosted_rate = math.sin((2*k+1)*theta)**2
    assert abs(moved[0]**2 - boosted_rate) < 3e-13
    assert 1-boosted_rate <= p + 1e-13
    entropy_transcript = (1 + 1/p)*hbits(p)
    entropy_stopping = hbits(p)+(1-p)*hbits(second_success)/second_success
    return dict(first_success=clean(p), Q_tests_mean=clean(1 + 1/(2*p)),
                P_tests_mean=clean(1/(2*p)), Q_tests_for_99_percent=checks,
                abort_at_cutoff=clean(tail), full_receipt_bits=clean(entropy_transcript),
                stopping_receipt_bits=clean(entropy_stopping),
                coherent_rotation_pairs=k, coherent_first_read_success=clean(boosted_rate),
                fallback_Q_tests_unconditional=clean((1-boosted_rate)/second_success))


def history_channel(p, r):
    # i,j matrix element of the cross-sector channel. Sum all actual P/Q histories.
    first = math.sqrt(p*r)
    terminal = 2*math.sqrt(p*(1-p)*r*(1-r))
    survival = (1-p)*(1-r) + p*r
    bad = math.sqrt((1-p)*(1-r))
    seen = first
    while bad > 1e-12:
        seen += bad * terminal
        bad *= survival
    closed = first * (2-p-r) / (p+r-2*p*r)
    assert abs(seen-closed) < 1e-10
    return closed


def matrix_checks(probabilities):
    d = len(probabilities)
    identity = np.eye(d)
    s = np.diag(np.sqrt(probabilities))
    c = np.diag(np.sqrt(1-probabilities))
    init = np.vstack([s,c])
    P = init @ init.T
    Q = np.block([[identity, np.zeros_like(identity)], [np.zeros_like(identity), np.zeros_like(identity)]])
    assert np.allclose(init.T @ Q @ init, np.diag(probabilities))
    no_Q = np.eye(2*d)-Q
    no_P = np.eye(2*d)-P
    # Compare all early stop amplitudes using the full two-projector matrix.
    branches = [(no_Q @ init, np.sqrt(1-probabilities))]
    for _ in range(4):
        onwards = []
        for frame, diag in branches:
            for prop, survival in ((P, 1-probabilities), (no_P, probabilities)):
                hit = Q @ prop @ frame
                keep = no_Q @ prop @ frame
                expected = diag*np.sqrt(probabilities*(1-probabilities))
                sign = 1 if prop is P else -1
                assert np.allclose(hit[:d], np.diag(sign*expected))
                assert np.allclose(keep[d:], np.diag(diag*survival))
                onwards.append((keep,diag*survival))
        branches = onwards


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    d = cfg["dimension"]
    out = {}
    for m in cfg["polarized_ranks"]:
        n = d-m
        count = math.comb(d,m)
        p = 1/(count**2 * (m*m+n*n))
        matrix_checks(np.full(d,p))
        out[str(m)] = retry_summary(p,cfg["maximum_aborted_fraction"])
    m = 2
    count = math.comb(d,m)
    angle = math.pi*cfg["unbalanced_angle_in_pi_units"]
    p = (math.cos(angle)/(m*count))**2
    r = (math.sin(angle)/((d-m)*count))**2
    matrix_checks(np.array([p]*m+[r]*(d-m)))
    overlap = history_channel(p,r)
    out["misbalanced_rank_two"] = dict(one_pass_sectors=[clean(p),clean(r)],
                    recorded_history_coherence=clean(overlap),
                    equal_sector_pair_return_after_ideal_phase_correction=clean((1+overlap)/2))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = json.dumps(calculate(), indent=2, sort_keys=True) + "\n"
    target = HERE/"results.json"
    if args.check:
        if target.read_text(encoding="utf-8") != raw:
            raise SystemExit("Stored results differ.")
    else:
        with target.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(raw)
    print("2578 main",hashlib.sha256(raw.encode()).hexdigest()[:12])
