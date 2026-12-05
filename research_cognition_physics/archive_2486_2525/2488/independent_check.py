"""Check the sharp tradeoff for two separate operative reference readers."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def log_state(state):
    vals, vecs = np.linalg.eigh(state)
    if vals.min() <= 0:
        raise ValueError("Reference must be faithful for this calculation")
    return (vecs * np.log(vals)) @ vecs.conj().T


def span(operator):
    vals = np.linalg.eigvalsh(operator)
    return float(vals[-1] - vals[0])


def marginals(state, dims):
    da, db, de = dims
    tensor = state.reshape(da, db, de, da, db, de)
    return np.einsum("abeAbe->aA", tensor), np.einsum("abeaBe->bB", tensor)


def errors(sigma, tau, dims):
    da, db, de = dims
    sigma_a, sigma_b = marginals(sigma, dims)
    tau_a, tau_b = marginals(tau, dims)
    full = log_state(sigma) - log_state(tau)
    a = log_state(sigma_a) - log_state(tau_a)
    b = log_state(sigma_b) - log_state(tau_b)
    ea = span(full - np.kron(a, np.eye(db * de)))
    eb = span(full - np.kron(np.eye(da), np.kron(b, np.eye(de))))
    assert max(span(full), span(a) + span(b)) <= ea + eb + 5e-10
    relative_loss_b = np.trace(sigma @ full).real - np.trace(sigma_b @ b).real
    return np.array([span(full), span(a), span(b), ea, eb, relative_loss_b])


def noisy_page(w, eta):
    x = np.array([[0, 1], [1, 0]])
    z = np.diag([1, -1])
    dark = (np.eye(2) - 0.6 * x) / 2
    gate = (2 * x + math.sqrt(5) * z) / 3
    source = [dark, gate @ dark @ gate.T]
    out = np.zeros((8, 8))
    for a, prob in enumerate((1 - w, w)):
        for b in range(2):
            start = 2 * (2 * a + b)
            out[start:start + 2, start:start + 2] = prob * (1-eta if a == b else eta) * source[a]
    return out


def ion_pair_bound():
    inputs = json.loads((HERE.parent / "2487/inputs.json").read_text(encoding="utf-8"))
    axes = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1,-1])]
    identity = np.eye(2)
    outcomes = np.array([[1,1], [1,-1], [-1,1], [-1,-1]])
    minima, frequencies, lower_eigenvalues = [], [], []
    alpha_tomo, alpha_prob = 0.025, 0.025
    for label in ("GS", "ES"):
        counts = np.asarray(inputs["data_by_prep"][label]["counts"], dtype=int).sum(axis=0)
        totals = counts.sum(axis=-1)
        assert np.all(totals == 5400)
        event_count = int(counts[2,2,1])
        frequencies.append(event_count / totals[2,2])
        state = np.eye(4, dtype=complex)
        for i, axis in enumerate(axes):
            first = counts[i].sum(axis=0) @ outcomes[:,0] / totals[i].sum()
            second = counts[:,i].sum(axis=0) @ outcomes[:,1] / totals[:,i].sum()
            state += first * np.kron(axis, identity) + second * np.kron(identity, axis)
            for j, other in enumerate(axes):
                correlation = counts[i,j] @ (outcomes[:,0] * outcomes[:,1]) / totals[i,j]
                state += correlation * np.kron(axis, other)
        smallest = float(np.linalg.eigvalsh(state / 4)[0])
        minima.append(smallest)
        # Simultaneous control of 30 bounded Pauli means across both preparations.
        frob_error = 0.5 * math.sqrt(2*math.log(60 / alpha_tomo) * (9/5400 + 6/16200))
        lower_eigenvalues.append(smallest - frob_error)
    assert min(lower_eigenvalues) > 0.0
    # All four ZZ effects in both preparations, so selection within this group is covered.
    two_mean_error = 2 * math.sqrt(math.log(16 / alpha_prob) / (2 * 5400))
    t = abs(frequencies[0] - frequencies[1]) - two_mean_error
    assert 0 < t < 1
    return {"ZZ_plus_minus_frequencies": [round(float(p), 10) for p in frequencies],
            "lower_trace_distance": round(t, 10),
            "linear_estimate_smallest_eigenvalues": [round(x, 10) for x in minima],
            "lower_early_eigenvalues": [round(x, 10) for x in lower_eigenvalues],
            "lower_larger_unrestricted_local_error_nat": round(math.log((1+t)/(1-t)), 10),
            "joint_statistical_confidence": 0.95}


def calculate():
    def rounded(v):
        return [round(float(x), 10) for x in v]
    out = {"columns": ["early_span", "A_span", "B_span", "A_error", "B_error", "B_relative_loss"]}
    s = np.array([[0.64, 0.11], [0.11, 0.36]])
    t = np.array([[0.43, -0.18], [-0.18, 0.57]])
    paired = errors(np.kron(s, s), np.kron(t, t), (2, 2, 1))
    assert np.linalg.norm(s @ t - t @ s) > 0.01
    np.testing.assert_allclose(paired[[3, 4]], 0.5 * paired[0], atol=1e-12)
    out["equal_strength_independent_sources"] = rounded(paired)
    rows = []
    for eta in (0.2, 0.01, 0.000001):
        values = errors(noisy_page(0.25, eta), noisy_page(1/3, eta), (2, 2, 2))
        assert abs(values[3]) < 1e-9
        assert abs(values[4] - values[1] - values[2]) < 1e-9
        rows.append({"eta": eta, "values": rounded(values)})
    out["paid_page_physical_source"] = rows
    out["two_ions_real_counts"] = ion_pair_bound()
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.dumps(calculate(), indent=2) + "\n"
    path = HERE / "independent_results.json"
    if args.check:
        if path.read_text(encoding="utf-8") != data:
            raise ValueError("Disjoint reference errors changed")
    else:
        path.write_text(data, encoding="utf-8")
    print("2488 independent", hashlib.sha256(data.encode()).hexdigest()[:12])
