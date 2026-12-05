"""Independent receipt/capacity check for a sample versus a callable channel."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def phase_menu(size, queries):
    # |n> is encoded as an excitation word of weight n on q ordinary gate calls.
    n = np.arange(queries + 1)[:, None]
    settings = np.arange(size)[None, :]
    out = np.exp(2j * np.pi * n * settings / size) / np.sqrt(queries + 1)
    measurement_sum = np.zeros((queries+1, queries+1), dtype=complex)
    correct = []
    for index in range(size):
        state = out[:, index]
        outcome = (queries + 1) * np.outer(state, state.conj()) / size
        measurement_sum += outcome
        correct.append(np.vdot(state, outcome @ state).real)
    assert np.linalg.norm(measurement_sum - np.eye(queries+1)) < 1e-12
    assert max(abs(p - (queries+1)/size) for p in correct) < 1e-12
    if queries == size-1:
        assert np.linalg.norm(out.conj().T @ out - np.eye(size)) < 1e-12
    return {"menu": size, "calls": queries, "success": round(float(np.mean(correct)), 10)}


def explicit_three_calls():
    phases = 2*np.pi*np.arange(4)/4
    input_vector = np.zeros(8, dtype=complex)
    input_vector[[0, 1, 3, 7]] = 0.5
    outputs = []
    for phase in phases:
        gate = np.diag([1, np.exp(1j*phase)])
        outputs.append(np.kron(np.kron(gate, gate), gate) @ input_vector)
    assert np.linalg.norm(np.array(outputs).conj() @ np.array(outputs).T-np.eye(4)) < 1e-12
    # Choi overlap for adjacent unknown phase settings, even as the outputs above are orthogonal.
    adjacent = abs((1 + np.exp(1j*phases[1]))/2)**2
    assert abs(adjacent - 0.5) < 1e-12
    return round(float(adjacent), 10)


def run():
    menus = [phase_menu(m, q) for m in (5, 8, 17) for q in (0, 1, m//2, m-1)]
    return {"round": 2719, "one_sample_choi_overlap_squared": explicit_three_calls(),
            "intact_phase_gate_menu": menus}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = run()
    path = HERE / "independent_results.json"
    if check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("2719 independent verified", hashlib.sha256(path.read_bytes()).hexdigest()[:12])
