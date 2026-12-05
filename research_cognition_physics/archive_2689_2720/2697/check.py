"""Two independently occupied carriers, Bell routing, and a local encounter flag."""
import argparse
import json
from math import cos, sin
from pathlib import Path

import numpy as np


I = np.eye(2, dtype=complex)
X = I[::-1]
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
AXES = (X, Y, Z)
BELLS = np.column_stack([(np.kron(I, p) @ np.eye(2).reshape(4)) / np.sqrt(2)
                         for p in (I, X, Z, X @ Z)]).T.reshape(4, 2, 2)
SINGLET = np.array([[0, 1], [-1, 0]], complex) / np.sqrt(2)


def unitary(q):
    return q[0] * I + 1j * sum(x * s for x, s in zip(q[1:], AXES))


def branch_responses(u, v):
    # Indices of each program: input Bell half, routed output half.
    first = (np.kron(I, u) @ BELLS[0].reshape(4)).reshape(2, 2)
    second = (np.kron(I, v) @ BELLS[0].reshape(4)).reshape(2, 2)
    branches = np.einsum("ab,cf,dg,kac,lbd->klfg", SINGLET, first, second, BELLS.conj(), BELLS.conj())
    assert np.allclose(np.sum(abs(branches)**2, axis=(2, 3)), np.ones((4, 4)) / 16, rtol=0, atol=2e-14)
    return branches


def run_routing(u, v, opposite, depolarized=False):
    branches = branch_responses(u, v)
    # L0,L1,R0,R1 and unmoved source, ordered independently for both carriers.
    destinations = np.zeros((5, 5))
    for h in AXES:
        _, frame = np.linalg.eigh(h)
        amps = np.einsum("is,klij,jt->klst", frame.conj(), branches, frame.conj())
        probs = abs(amps)**2
        if depolarized:
            probs[:] = 1 / 64
        for k, l, s, t in np.ndindex(4, 4, 2, 2):
            for common in (0, 1):
                a = 2 * s + common if k == 0 else 4
                b = 2 * (1 - t) + (common ^ opposite) if l == 0 else 4
                destinations[a, b] += probs[k, l, s, t] / 6
    assert abs(destinations.sum() - 1) < 4e-14
    mark = sum(destinations[a, a] for a in range(4))
    return float(mark), destinations


def occupancy_and_payload():
    # One neutral branch: move the complete unknown two-carrier/four-level partner
    # state to occupied docks and perform the encounter toggle on a blank marker.
    rng = np.random.default_rng(2015)
    cargo = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    cargo /= np.linalg.norm(cargo)
    addr = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    addr /= np.linalg.norm(addr)
    out = np.zeros((4, 4, 2, 4, 4), complex)
    for a, b in np.ndindex(4, 4):
        out[a, b, int(a == b)] = addr[a, b] * cargo
    # Retain all lane labels while retrieving the payload at the end.
    columns = out.reshape(-1, 16)
    restored = columns.T @ columns.conj()
    assert np.allclose(restored, np.outer(cargo.reshape(-1), cargo.conj().reshape(-1)), rtol=0, atol=2e-14)
    assert abs(np.sum(abs(out[:, :, 1])**2) - np.sum(abs(np.diag(addr))**2)) < 2e-14


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    occupancy_and_payload()
    rng = np.random.default_rng(2697)
    inputs = rng.normal(size=(24, 2, 4))
    inputs /= np.linalg.norm(inputs, axis=2, keepdims=True)
    named = [[I, I], [I, 1j * X], [I, cos(.4) * I + 1j * sin(.4) * Y]]
    samples = []
    residual = 0.
    for i, (u, v) in enumerate(named + [[unitary(x), unitary(y)] for x, y in inputs]):
        c2 = abs(np.trace(u.conj().T @ v) / 2)**2
        old_squared_distance = max(0, 1 - c2) / 16
        aligned, a = run_routing(u, v, 0)
        disjoint, b = run_routing(u, v, 1)
        assert disjoint == 0
        assert np.allclose(a.sum(axis=0), b.sum(axis=0), rtol=0, atol=2e-14)
        assert np.allclose(a.sum(axis=1), b.sum(axis=1), rtol=0, atol=2e-14)
        # Forgetting fine docks recovers the same *joint* coarse receipt table.
        group = np.array([[1,1,0,0,0],[0,0,1,1,0],[0,0,0,0,1]])
        assert np.allclose(group @ a @ group.T, group @ b @ group.T, rtol=0, atol=2e-14)
        contrast = abs(1.5 * (1/16 - aligned) - old_squared_distance)
        residual = max(residual, contrast)
        assert contrast < 3e-14
        if i < len(named):
            samples.append({"c_squared": round(float(c2), 10), "aligned_encounter": round(aligned, 10),
                            "disjoint_encounter": disjoint,
                            "conditional_on_two_neutral": round(16 * aligned, 10)})
    assert abs(run_routing(I, I, 0, depolarized=True)[0] - 1/32) < 2e-14
    result = {"round": 2697, "unitary_pairs": len(inputs) + len(named), "bell_outcome_pairs": 16,
              "common_read_axes": 3, "named_comparisons": samples,
              "distance_squared_identity_max_residual": round(float(residual), 13),
              "individually_maximally_mixed_independent_address_encounter": 1/32,
              "comparison_scope": "fixed contact rule; two other participants can keep arbitrary passive payload partners"}
    path = Path(__file__).with_name("results.json")
    if checking:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("2697 verified", result["unitary_pairs"], samples[0], samples[1])


if __name__ == "__main__":
    main()
