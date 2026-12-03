"""Compare actual bath-energy instruments with visible energy-difference instruments."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


RESULTS = Path(__file__).with_name("independent_results.json")
I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]])
PHI = np.eye(2).reshape(4) / math.sqrt(2)
PSI = np.kron(X, I2) @ PHI


def real(value):
    return float(f"{float(value):.10g}")


def add(blocks, label, matrix):
    blocks[label] = blocks.get(label, 0) + matrix


def instrument(unitary, system_energies, bath_energies, bath_populations, vector):
    theta = unitary.reshape(2, 2, 2, 2)  # system out, bath out, system in, bath in
    actual, reconstructed = {}, {}
    for a, probability in enumerate(bath_populations):
        for b in range(2):
            matrix = math.sqrt(probability) * theta[:, b, :, a]
            out = np.kron(matrix, I2) @ vector
            add(actual, bath_energies[b] - bath_energies[a], np.outer(out, out.conj()))
            diffs = [[ei - eo for ei in system_energies] for eo in system_energies]
            for q in {x for row in diffs for x in row}:
                part = matrix * np.equal(diffs, q)
                out = np.kron(part, I2) @ vector
                add(reconstructed, q, np.outer(out, out.conj()))
    for blocks in (actual, reconstructed):
        assert abs(sum(np.trace(m).real for m in blocks.values()) - 1) < 2e-13
    return actual, reconstructed


def trace_distance(a, b):
    return sum(np.sum(np.abs(np.linalg.eigvalsh(a.get(q, 0) - b.get(q, 0))))
               for q in a.keys() | b.keys()) / 2


def certify(unitary, es, eb, pb, vector):
    h_total = np.diag([s + b for s in es for b in eb])
    gap = min(abs(x-y) for x in h_total.diagonal() for y in h_total.diagonal() if x != y)
    eta = np.linalg.norm(h_total @ unitary - unitary @ h_total, ord=2)
    a, r = instrument(unitary, es, eb, pb, vector)
    distance = trace_distance(a, r)
    bound = min(1.0, 24*math.log(2)/math.pi * eta/gap)
    assert distance <= bound + 2e-13
    return a, r, distance, eta, bound


def run():
    bit = .05
    rotate = math.cos(bit)*I2 - 1j*math.sin(bit)*X
    u = np.kron(rotate, I2)
    es = np.array([0, 1])
    pb = (.7, .3)
    a, r, dist, eta, general = certify(u, es, es, pb, PHI)
    s, c = math.sin(bit), math.cos(bit)
    expected = (s*s + math.sqrt(s**4+4*c*c*s*s)) / 2
    current = -1j*np.outer(PSI, PHI) + 1j*np.outer(PHI, PSI)
    signal = np.trace(current @ (a[0]-r[0])).real
    assert abs(dist-expected) < 1e-13 and abs(eta-s) < 1e-13
    assert abs(signal-2*s*c) < 1e-13 and np.trace(r[0] @ current).real == 0
    pop = {q: np.diag(np.diag(m)) for q, m in a.items()}
    pop_r = {q: np.diag(np.diag(m)) for q, m in r.items()}
    assert abs(trace_distance(pop, pop_r)-s*s) < 1e-13
    # A finite-coherence exact energy-preserving exchange and one biased version.
    alpha = .37
    exchange = np.eye(4, dtype=complex)
    exchange[1:3,1:3] = math.cos(alpha)*I2 - 1j*math.sin(alpha)*X
    _, _, exact, _, _ = certify(exchange, es, es, pb, PHI)
    _, _, imperfect, imperfect_eta, _ = certify(u @ exchange, es, es, pb, PHI)
    assert exact < 1e-14 and imperfect <= math.pi*imperfect_eta
    # Incommensurate bath with known noninteger true heat.  Fractional labels
    # are unnecessary: only exact zero and distinct signed bath/system gaps occur.
    eb = np.array([0, math.sqrt(2)])
    slight = np.eye(4, dtype=complex)
    slight[1:3,1:3] = math.cos(bit)*I2 - 1j*math.sin(bit)*X
    _, _, mismatch, narrow_eta, narrow_bound = certify(slight, es, eb, pb, PHI)
    assert mismatch > 0
    return {
        "schema": "2366 independent, approximate conservation, original partner",
        "trace_distance_convention": "one half of the joint output trace norm",
        "energy_grid_trace_distance_coefficient": real(math.pi),
        "arbitrary_distinct_energies_coefficient": real(24*math.log(2)/math.pi),
        "small_rotation": {"theta": bit, "eta_over_gap": real(eta),
             "classical_joint_TV": real(s*s), "joint_partner_distance": real(dist),
             "coherent_current_contrast": real(signal), "grid_upper_bound": real(math.pi*eta)},
        "exchange_with_same_bath_states": {"exact_distance": real(exact),
             "after_small_rotation_distance": real(imperfect),
             "grid_bound": real(math.pi*imperfect_eta)},
        "noncommensurate": {"bath_gap": real(eb[1]), "distinct_total_gap": real(eb[1]-1),
             "commutator_norm": real(narrow_eta), "distance": real(mismatch),
             "kernel_bound": real(narrow_bound)},
        "responding_input": "system maximally entangled with a two-level past partner",
        "bath": "independent diagonal (0.7,0.3), no label missed",
    }


if __name__ == "__main__":
    raw = (json.dumps(run(), indent=2, ensure_ascii=False) + "\n").encode()
    if sys.argv[1:] == ["--check"]:
        assert RESULTS.read_bytes() == raw
    elif sys.argv[1:]:
        raise SystemExit("Usage: independent_check.py [--check]")
    else:
        with RESULTS.open("xb") as target:
            target.write(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
