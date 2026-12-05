"""Independent continuous propagation with an initially private entangled cargo."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def trace_distance(left, right):
    return np.sum(np.abs(np.linalg.eigvalsh(left - right))) / 2


def suffix_states(wave, cut):
    # The vacuum on the suffix is a genuine outcome. All spin-carrying arrivals
    # interfere across suffix sites, and their inaccessible reference is kept.
    tail = wave[cut:]
    dim = 1 + 2*len(tail)
    transfer = np.zeros((dim, 2), dtype=complex)
    transfer[1::2, 0] = tail
    transfer[2::2, 1] = tail
    no_arrival = max(0, 1 - np.vdot(tail, tail).real)
    vacuum = np.zeros((dim, dim))
    vacuum[0, 0] = no_arrival
    lost = np.kron(vacuum, np.eye(2) / 2)
    psi = transfer.reshape(-1) / math.sqrt(2)
    bell = np.outer(psi, psi.conj()) + lost
    mixed = np.kron(transfer @ transfer.conj().T / 2, np.eye(2) / 2) + lost
    return bell, mixed


def simultaneous_edges():
    couplings = np.array([0.7, 1.1, 0.6, 0.9, 0.8])
    hamiltonian = np.diag(couplings, 1) + np.diag(couplings, -1)
    values, vectors = np.linalg.eigh(hamiltonian)
    output = []
    for t in (0.42, 0.7, 1.1):
        wave = (vectors*np.exp(-1j*values*t)) @ vectors[0].conj()
        for cut in range(1, len(wave)):
            correct, independent = suffix_states(wave, cut)
            ratio = trace_distance(correct, independent) / 0.75
            expected = np.vdot(wave[cut:],wave[cut:]).real
            assert abs(ratio - expected) < 1e-12
            bound = np.prod(2*couplings[:cut]) * t**cut / math.factorial(cut)
            assert ratio <= bound + 1e-13 and ratio > 0
            output.append({"time": t, "cut": cut, "relative_distinguishability": float(f"{ratio:.10g}"),
                           "ordered_exposure_upper": float(f"{bound:.10g}")})
    return output


def serial_orders():
    # Rank-two rotations with a unit norm and pulse area pi/2; detector at site 2.
    output = []
    for ordering in ((0, 1), (1, 0)):
        wave = np.array([1,0,0], dtype=complex)
        for edge in ordering:
            wave[edge:edge+2] = -1j * wave[edge:edge+2][::-1]
        probabilities = [float(np.vdot(wave[j:], wave[j:]).real) for j in (1, 2)]
        assert sum(probabilities) <= 2*math.pi
        output.append(probabilities)
    assert output == [[1,1],[1,0]]
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    data = {"round": 2726, "continuous_chain":simultaneous_edges(),
            "serial_aligned_and_reversed_suffixes":serial_orders()}
    raw = (json.dumps(data, ensure_ascii=False, indent=2)+"\n").encode()
    target = Path(__file__).with_name("independent_results.json")
    if opts.check:
        assert target.read_bytes() == raw
    else:
        target.write_bytes(raw)
    print("2726 independent verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
