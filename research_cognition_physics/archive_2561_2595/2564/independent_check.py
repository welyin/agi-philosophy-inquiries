"""Test backward-message limits on the archived six-store material, including old partners."""
import argparse
import hashlib
import importlib.util
import json
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def old_machine():
    source = HERE.parent / "../archive_2486_2525/2516"
    spec = importlib.util.spec_from_file_location("round2516_six_store", source / "check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TwoTracks(json.loads((source / "inputs.json").read_bytes()))


def blank_component(machine, extra):
    neighbors = [set() for _ in machine.basis]
    edge_families = list(machine.edges)
    if extra:
        # Positive track first: at the shared first coordinate 11 <-> 02.
        edge_families.append(machine.edges_for([0, 3], (1, 1), (0, 2)))
    for first, second in edge_families:
        for a, b in zip(first, second):
            neighbors[a].add(b)
            neighbors[b].add(a)
    pending = [machine.blank]
    reached = {machine.blank}
    while pending:
        a = pending.pop()
        fresh = neighbors[a] - reached
        reached.update(fresh)
        pending.extend(fresh)
    return set(machine.basis[i] for i in reached)


def fourier_test(k, n, symbols):
    """Use independent pointer b; receiver gets b modulo symbols and corrects one phase."""
    phase = np.exp(2j * np.pi * np.arange(k) / k)
    # Actual R,S partners have n labels. Reorder attainable labels first.
    # A Fourier-outcome vector has only k surviving diagonal |jj> entries.
    target = np.ones(n) / np.sqrt(n)
    score = 0.0
    success = 0.0
    for b in range(k):
        correction = b % symbols
        branch = np.zeros(n, dtype=complex)
        branch[:k] = phase**(b-correction) / np.sqrt(k*n)
        score += abs(np.vdot(target, branch))**2
        success += np.vdot(branch, branch).real
    assert np.isclose(success, k/n)
    assert np.isclose(score, k*min(symbols, k)/n**2)
    return round(float(score), 10)


def calculate():
    machine = old_machine()
    words = {w + tuple(2-u for u in w) for w in product(range(3), repeat=3)}
    examples = []
    for extra, sizes in [(False, (5, 3)), (True, (8, 6))]:
        component = blank_component(machine, extra)
        available = sorted(component & words)
        k, n = len(available), len(words)
        assert (len(component), k) == sizes
        scores = [fourier_test(k, n, m) for m in (1, 2, k)]
        logical = [fourier_test(k, k, m) for m in (1, 2, k)]
        examples.append({"component": len(component), "reachable_words": available,
                         "return_symbols": [1, 2, k],
                         "raw_accept_probability": round(k/n, 10),
                         "raw_blank_and_original_Bell_score": scores,
                         "promised_input_Bell_score": logical})
    channel = np.array([[.84, .10, .06], [.22, .75, .03], [.13, .08, .79]])
    assert np.allclose(channel.sum(axis=1), 1)
    # Explicitly score every received-symbol conditional phase correction.
    ph = np.exp(2j*np.pi*np.arange(3)/3)
    opt = 0
    for rule in product(range(3), repeat=3):
        val = sum(channel[b, y]*abs(np.mean(ph**(b-rule[y])))**2/3
                  for b in range(3) for y in range(3))
        opt = max(opt, val)
    assert np.isclose(opt, np.max(channel, axis=0).sum()/3)
    return {"six_store_tests": examples, "synthetic_classical_feedback": channel.tolist(),
            "ternary_promised_best_Bell_score": round(float(opt), 10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2) + "\n").encode()
    path = HERE / "independent_results.json"
    if args.check:
        assert path.read_bytes() == data
    else:
        path.write_bytes(data)
    print("2564 independent", hashlib.sha256(data).hexdigest()[:12])
