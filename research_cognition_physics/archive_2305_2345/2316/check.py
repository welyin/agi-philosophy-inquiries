"""Closed daughter dwell, paid storage routing, and a finite orbit certificate."""
import argparse
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_bytes())


def physical_spin_generators(old, pairs):
    columns = old.physical_basis()
    code = np.eye(5)[:, 1:4]

    def swap(i, j):
        perm = columns.reshape((2,)*6+(5,)).swapaxes(i, j).reshape(64, 5)
        return columns.conj().T @ perm

    proj = [(np.eye(5)-swap(a, b))/2 for a, b in pairs]

    def echo(i, j, time):
        terms = [(-1)**(p+q)*swap(a, b)/2
                 for p, a in enumerate(pairs[i]) for q, b in enumerate(pairs[j])]
        half = old.unitary(sum(terms), time/2)
        phase = old.unitary(proj[i]+proj[j], -math.pi/2)
        return phase @ half @ phase.conj().T @ half

    fixed = echo(1, 2, math.pi/4) @ echo(0, 1, math.acos(1/math.sqrt(3)))
    projector = fixed @ proj[0] @ fixed.conj().T
    vector = code.T @ fixed @ code[:, 0]
    np.testing.assert_allclose(abs(vector)**2, np.ones(3)/3, atol=3e-14)
    small = code.T @ projector @ code
    np.testing.assert_allclose(small, np.outer(vector, vector.conj()), atol=4e-14)
    np.testing.assert_allclose(projector @ code, code @ small, atol=4e-14)
    return columns @ code, vector, small, [code.T @ p @ code for p in proj]


def check_roles(leaves):
    singlet = np.array([0, 1, -1, 0])/np.sqrt(2.)
    daughter = np.kron(leaves, singlet[:, None])
    def swap_17(x):
        return x.reshape((2,)*8+(3,)).swapaxes(0, 6).reshape(256, 3)
    def in_singlet(x):
        return (x.reshape(64, 4, 3)*singlet[None, :, None]).sum(axis=1)[:, None, :] * singlet[None, :, None]
    parent = (2/math.sqrt(3))*(swap_17(daughter)-daughter/2)
    np.testing.assert_allclose(in_singlet(parent), 0, atol=2e-14)
    np.testing.assert_allclose(parent.conj().T @ parent, np.eye(3), atol=2e-14)
    np.testing.assert_allclose(in_singlet(swap_17(parent)).reshape(256, 3),
                               math.sqrt(3)/2*daughter, atol=2e-14)


def mode_swap(number):
    generator = np.zeros((number+1, number+1))
    for n in range(number):
        generator[n, n+1] = generator[n+1, n] = math.sqrt((n+1)*(number-n))
    eig, v = np.linalg.eigh(generator)
    balanced = (v*np.exp(-1j*math.pi*eig/4)) @ v.T
    full = balanced @ balanced
    np.testing.assert_allclose(full, (-1j)**number*np.eye(number+1)[::-1], atol=8e-14)
    return full


def numeric(value):
    # Hash numeric predictions at a precision below the direct unitary error tests.
    return round(float(value), 10)


def cartesian(value):
    return [numeric(value.real), numeric(value.imag)]


def calculate():
    cfg = read("inputs.json")
    spec = importlib.util.spec_from_file_location("round2283_spin", HERE / cfg["original_six_spins"])
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    pairs = [[i-1 for i in pair] for pair in read(cfg["ancestral_supply"])["active_pairs"]]
    leaves, v, P, projections = physical_spin_generators(old, pairs)
    check_roles(leaves)
    start = read(cfg["old_transaction"])["same_initial_tag_j_W_R_H"]
    _, j, w, r, h = start
    assert (j, w, r, h) == (1, 2, 14, 0)
    moves = []
    for swap in (False, True):
        k = r-8
        u, k2 = (k, w) if swap else (w, k)
        if swap:
            assert abs(mode_swap(w+k)[k2, k]) > 1-1e-13
        steps = [[7, w, r], [15, w, k], [15, u, k2], [7, u, k2+8]]
        path = steps + steps[-2::-1]
        assert all(e + a + b + j*j + h == 24 for e, a, b in path)
        assert path[0] == path[-1]
        moves.append(path)
    counts = [path[3][2] for path in moves]
    assert counts == cfg["daughter_stock_levels"]
    B = sum(s*p for s, p in zip(cfg["singlet_shifts"], projections))
    drift = cfg["rank_one_frequency_in_clock_units"]*P
    rate = cfg["count_slope_in_clock_units"]
    hamiltonians = [drift + rate*(k-cfg["baseline"])*B for k in counts]
    t = cfg["hold_time"]
    V = old.unitary(hamiltonians[1], t)
    Q = old.unitary(hamiltonians[0], cfg["rank_one_phase_time"])
    shifted = Q @ V @ Q.conj().T
    z = np.trace((shifted@V).conj().T @ V @ shifted)/3
    simple = np.trace((Q@V).conj().T @ V @ Q)/3
    assert abs(simple.imag)<1e-13 and z.imag > 0.3
    columns = np.column_stack([v, V@v, V@V@v])
    gram = columns.conj().T @ columns
    m1, m2 = gram[0, 1], gram[0, 2]
    determinant = 1-2*abs(m1)**2-abs(m2)**2 + 2*(m1**2*m2.conjugate()).real
    assert abs(determinant-np.linalg.det(gram)) < 1e-13
    margin = min(np.linalg.eigvalsh(gram))
    tol = cfg["gram_amplitude_error_example"]
    assert margin > 2*tol and abs(m1)>tol
    flags = np.column_stack([v, B@v, B@B@v])
    assert abs(abs(np.linalg.det(flags))**2-4/3) < 1e-13
    assert old.traceless_lie_dimension(hamiltonians) == 8
    # The single imbalance contact from 2315 also works without any new slope.
    original_imbalance = projections[1] - projections[2]
    original_flags = np.column_stack([v, original_imbalance@v, original_imbalance@original_imbalance@v])
    original_det = abs(np.linalg.det(original_flags))**2
    assert abs(original_det-4/27) < 1e-13
    traceless_B = -4/3*(projections[0]-projections[1]) - 5/3*original_imbalance
    np.testing.assert_allclose(B, traceless_B+4/3*np.eye(3), atol=2e-14)
    comm_norm = np.linalg.norm(P@B-B@P, 2)
    slices = 128
    step = old.unitary(P,t/slices) @ old.unitary(-B,t/slices)
    sliced = np.linalg.matrix_power(step, slices)
    op_error = np.linalg.norm(sliced-V, 2)
    op_bound = t*t*comm_norm/(2*slices)
    assert op_error < op_bound+2e-13 and 2*op_bound < tol
    cycle = np.roll(np.eye(3), 1, axis=0)
    base = np.eye(3)[:, 0]
    orth = np.column_stack([base, cycle@base, cycle@cycle@base])
    np.testing.assert_array_equal(orth.T@orth, np.eye(3))
    return {"round": 2316, "daughter_parent_work_radiation_closed_paths": moves,
            "squared_krylov_determinant": numeric(abs(np.linalg.det(flags))**2),
            "using_original_singlet_imbalance_squared_krylov_determinant": numeric(original_det),
            "split_pulse_realization": {"slices": slices, "one_hold_error": numeric(op_error),
                                          "one_hold_norm_bound": numeric(op_bound)},
            "orbit_amplitudes_m1_m2": [cartesian(m1), cartesian(m2)],
            "orbit_gram_determinant": numeric(determinant),
            "least_gram_eigenvalue": numeric(margin),
            "orbit_adjacent_overlap": numeric(abs(m1)),
            "amplitude_error_example": tol,
            "traceless_lie_dimension": 8,
            "simple_order_trace": cartesian(simple),
            "composite_order_trace": cartesian(z),
            "orthogonal_cycle_counterexample_gram_determinant": 1,
            "orthogonal_cycle_counterexample_connected_traceless_dimension": 2,
            "return_probability_given_ready_and_ideal_controls": 1,
            "physical_measurement": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    payload = (json.dumps(calculate(), indent=2, allow_nan=False)+"\n").encode()
    dest = HERE / "results.json"
    if parser.parse_args().check:
        if dest.read_bytes() != payload:
            raise SystemExit("2316 result mismatch")
    else:
        with dest.open("xb") as f:
            f.write(payload)
    print("2316", sha256(payload).hexdigest()[:12])
