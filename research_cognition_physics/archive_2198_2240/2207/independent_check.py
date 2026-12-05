"""Verify local exchange data, an end-point holdout, and bosonic minor readout."""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np


def projectors(angle):
    direction = np.array([[0, np.exp(-1j * angle)], [np.exp(1j * angle), 0]])
    return (np.eye(2) - direction) / 2, (np.eye(2) + direction) / 2


def thermal(angle, contrast):
    low, high = projectors(angle)
    return ((1 + contrast) * low + (1 - contrast) * high) / 2


def quench(source, target):
    return np.array([[np.trace(p @ q).real for q in projectors(target)]
                     for p in projectors(source)])


def high_port(angle, contrast):
    return np.trace(thermal(angle, contrast) @ projectors(0)[1]).real


def rounded(value):
    return round(float(value), 9) + 0.


def two_ports():
    contrast = .5
    segment = np.linspace(0, 1, 9)
    angles = math.pi / 2 * segment**3 * (10 - 15 * segment + 6 * segment**2)
    old_state = thermal(0, contrast)
    outcomes = {}
    for sign, label in ((1, "continue"), (-1, "retrace")):
        second = math.pi / 2 + sign * angles
        for i, first in enumerate(second):
            state = thermal(first, contrast)
            np.testing.assert_allclose(np.diag(state), [.5, .5], atol=1e-14)
            for j, last in enumerate(second):
                np.testing.assert_allclose(quench(first, last), quench(angles[i], angles[j]),
                                           atol=2e-15)
        half = high_port(second[4], contrast)
        end = high_port(second[-1], contrast)
        state = thermal(second[-1], contrast)
        fidelity = np.trace(old_state @ state).real + 2 * math.sqrt(
            np.linalg.det(old_state).real * np.linalg.det(state).real)
        np.testing.assert_allclose(fidelity, 1-contrast**2 * np.sin(second[-1]/2)**2)
        np.testing.assert_allclose(end, .5 + math.sqrt(2) * (half - .5))
        outcomes[label] = {"middle_high": rounded(half), "last_high": rounded(end),
                           "squared_uhlmann_fidelity": rounded(fidelity),
                           "abrupt_switch_work_over_gap": rounded(end-(1-contrast)/2)}
    # The held-out population law survives a common distribution over signs
    # even if the initial population imbalance depends on the sign.
    for weights in ([.5,.5], [.18,.82], [1.,0.]):
        sub = [(w, s, c) for w, s, c in zip(weights, (1,-1), (.23,.84))]
        mid = sum(w*high_port(math.pi/2+s*math.pi/4,c) for w,s,c in sub)
        end = sum(w*high_port(math.pi/2+s*math.pi/2,c) for w,s,c in sub)
        np.testing.assert_allclose(end, .5+math.sqrt(2)*(mid-.5), atol=1e-14)
    return outcomes


def four_port_matrix(phase):
    z = np.exp(1j * phase)
    return np.array([[1,1,1,1], [1,z,-1,-z], [1,-1,1,-1], [1,-z,-1,z]])/2


def pair_readout(unitary, p, q, overlap):
    pair_indices = list(combinations(range(len(p)),2))
    e2_input = sum(p[i]*p[j] for i,j in pair_indices)
    timed_apart = 0.
    timed_together = 0.
    reconstructed = 0.
    for i,j in pair_indices:
        for k,l in pair_indices:
            first = unitary[k,i]*unitary[l,j]
            second = unitary[k,j]*unitary[l,i]
            delayed = abs(first)**2 + abs(second)**2
            signal = delayed + 2 * overlap * (first*second.conjugate()).real
            weight = p[i]*p[j]*q[k]*q[l]
            timed_apart += weight * delayed / e2_input
            timed_together += weight * signal / e2_input
            inferred = delayed - (signal-delayed)/overlap
            np.testing.assert_allclose(inferred, abs(first-second)**2, atol=2e-15)
            reconstructed += weight * inferred
    singular = np.linalg.svd(np.sqrt(q)[:,None]*unitary*np.sqrt(p)[None,:],
                             compute_uv=False)
    true_e2 = sum((singular[i]*singular[j])**2 for i,j in pair_indices)
    np.testing.assert_allclose(reconstructed, true_e2, atol=2e-15)
    np.testing.assert_allclose(reconstructed, e2_input*(timed_apart -
                               (timed_together-timed_apart)/overlap), atol=2e-15)
    return {"delayed_raw_acceptance": rounded(timed_apart),
            "overlapped_raw_acceptance": rounded(timed_together),
            "weighted_minor_sum": rounded(reconstructed),
            "squared_uhlmann_fidelity": rounded(singular.sum()**2)}


def audit():
    p = np.array([.49,.47,.03,.01])
    q = np.array([.48,.46,.04,.02])
    rows = {}
    for label, phase in (("zero", 0.), ("half_pi", math.pi/2), ("pi", math.pi)):
        matrix = four_port_matrix(phase)
        np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(4), atol=1e-14)
        np.testing.assert_allclose(abs(matrix)**2, .25)
        rows[label] = pair_readout(matrix, p, q, .8)
    # Check against a general complex network and perfect temporal overlap.
    rng = np.random.default_rng(2207)
    generic, _ = np.linalg.qr(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))
    pair_readout(generic,p,q,1.)
    return {"two_port_effective_thermal_example":two_ports(),
            "four_port_synthetic_example":{"p":p.tolist(),"q":q.tolist(),
                                           "calibrated_overlap_squared":.8, "runs":rows}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result = audit()
    if parser.parse_args().check:
        assert result == json.loads(Path(__file__).with_name("independent_results.json").read_bytes())
        print("2207 verified finite end-point holdout and recovery of thermal minors with two photons")
    else:
        print(json.dumps(result,indent=2))
