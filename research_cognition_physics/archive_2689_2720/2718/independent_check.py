"""Sparse occupation replay plus one common adaptive receiving tree on a dyadic grid."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np


def switch(vector, i, j, theta):
    # Both vacant or both occupied form isolated one-dimensional sectors.
    out = {}
    for mask, amp in vector.items():
        if bool(mask & (1 << i)) == bool(mask & (1 << j)):
            out[mask] = out.get(mask, 0.) + amp
        else:
            other = mask ^ ((1 << i) | (1 << j))
            out[mask] = out.get(mask, 0.) + amp * np.cos(theta)
            out[other] = out.get(other, 0.) - 1j * amp * np.sin(theta)
    return out


def neighbor(v, port, adjoint=False):
    # V = S_(c0,port) R_(port,c1) S_(c0,port)^dagger.
    v = switch(v, 1, port, -np.pi/2)
    v = switch(v, port, 2, -np.pi/4 if adjoint else np.pi/4)
    return switch(v, 1, port, np.pi/2)


def latch(v, theta):
    # Ports [left-enable, c0, c1, vacant-right, complementary enable].
    v = neighbor(neighbor(v, 3, True), 0, True)
    v = switch(v, 1, 2, theta/2)
    v = neighbor(neighbor(v, 0), 3)
    return switch(v, 1, 2, theta/2)


def source_columns(theta):
    defect = 0.
    for n in (0, 1):
        ticket = (1 << 0) if n else (1 << 4)
        for bit in (1, 2):
            initial = ticket | (1 << bit)
            other = ticket | (1 << (3-bit))
            out = latch({initial: 1.}, theta)
            expected = {initial: np.cos(n*theta), other: -1j*np.sin(n*theta)}
            defect = max(defect, max(abs(out.get(k,0)-expected.get(k,0)) for k in set(out)|set(expected)))
    return defect


def decode(k, start, length, a, flip):
    K = 2**k
    r = max(1, math.ceil(np.pi/(a*length)))
    s = np.pi/(r*a*length)
    confusion = np.zeros((K, K))
    for j in range(K):
        b = start+length*j/K
        distribution = np.ones(1)
        for ell in range(k):
            calls = r*(2**(k-ell-1))
            updated = np.zeros(len(distribution)*2)
            for old, mass in enumerate(distribution):
                alpha = -2*calls*a*s*start - np.pi*old/2**ell
                theta = 2*calls*a*s*b + alpha
                p = (1+np.cos(theta))/2
                noisy = (1-flip)*p+flip*(1-p)
                updated[old] += mass*noisy
                updated[old+2**ell] += mass*(1-noisy)
            distribution = updated
        confusion[j] = distribution
    return confusion, r*(K-1), s


def main():
    errors = [source_columns(t) for t in np.linspace(-2.0, 2.0, 19)]
    table = []
    for k,L,B,a in ((2,0.,1.,np.pi),(3,-0.3,0.7,1.6),(5,0.1,0.75,2.0),(6,-0.8,1.4,0.79)):
        target, calls, strength = decode(k,L,B,a,0.)
        noisy, _, _ = decode(k,L,B,a,0.01)
        K=2**k
        errors += [np.max(np.abs(target-np.eye(K))),np.max(np.abs(noisy.sum(axis=1)-1)),
                   np.max(np.abs(np.diag(noisy)-(1-0.01)**k))]
        assert 0 < strength <= 1+1e-14
        table.append({"candidate_count":K, "native_calls":calls,
                      "exact_minimum_retained_dimension_from_this_task":K,
                      "noisy_mean_success":round(float(np.trace(noisy)/K),10),
                      "implied_retained_dimension_at_reported_mean":math.ceil(K*0.99**k)})
    assert max(errors)<2e-12
    return {"round":2718,"coherent_sparse_latch_and_truth_table_defect":"<2e-12",
            "gate_angles_including_negative":19,"noise":"independent 1% receiving-flag flips",
            "common_receiving_tree":table}


if __name__=="__main__":
    result=json.dumps(main(),indent=2)+"\n"
    path=Path(__file__).with_name("independent_results.json")
    if "--check" in sys.argv:
        assert path.read_text(encoding="utf8")==result
    else:
        path.write_text(result,encoding="utf8")
    print(hashlib.sha256(result.encode()).hexdigest()[:12])
