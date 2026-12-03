"""Heralded recovery of the original Bell partner after two clock and load records."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np


def quality_rate(kraus, target):
    """Joint rate per ready maximally entangled input with target per fresh flag."""
    small, large = np.linalg.eigvalsh(kraus.conj().T @ kraus)
    x = (1-np.sqrt(1-(2*target-1)**2))/2
    return min((small+large)/2, max(0, small)/(2*x))


def common_filter_cap(kraus):
    """Largest Bell overlap among all one-sided nonzero heralded CP filters."""
    base = np.eye(4).reshape((4, 2, 2)).astype(complex)
    numerator = np.zeros((4, 4), dtype=complex)
    denominator = np.zeros_like(numerator)
    for k in kraus:
        outputs = base @ k
        trace = np.trace(outputs, axis1=1, axis2=2)
        numerator += np.outer(trace.conj(), trace)
        columns = outputs.reshape(4, 4).T
        denominator += 2 * columns.conj().T @ columns
    eig, basis = np.linalg.eigh(denominator)
    assert eig[0] > 1e-10
    invroot = (basis/np.sqrt(eig)) @ basis.conj().T
    scores, vectors = np.linalg.eigh(invroot @ numerator @ invroot)
    operation = (invroot @ vectors[:, -1]).reshape(2, 2)
    operation /= np.linalg.norm(operation, ord=2)
    p = sum(np.linalg.norm(operation @ k)**2 for k in kraus)/2
    b = sum(abs(np.trace(operation @ k))**2 for k in kraus)/4
    assert abs(b/p-scores[-1]) < 1e-12 and p>0
    return float(scores[-1]), float(p)


def short(value):
    if isinstance(value, dict):
        return {key: short(x) for key, x in value.items()}
    if isinstance(value, list):
        return [short(x) for x in value]
    return round(float(value), 10)


def calculate():
    contrast, empty, c = 3/5, 3/4, 1/2
    rates = {str(f): 0.0 for f in [0.95, 0.99, 1.0]}
    before = dict(rates)
    branches = {}
    identities = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]])
    ring = -identities/2+1j*np.sqrt(3)*x/2
    no_exchange = [np.sqrt(empty)*np.diag([c, 1]), np.sqrt(1-empty)*np.diag([1, c])]
    # Moved-load events are rank one and cannot exceed Bell overlap 1/2.
    heat_up = np.sqrt(empty*(1-c*c))*np.diag([1, 0])
    heat_down = np.sqrt((1-empty)*(1-c*c))*np.diag([0, 1])
    load_total = np.zeros((2, 2), complex)
    pheat = np.zeros(3)
    # All heat records retain the actual number of the transferred excitation.
    for r, s in itertools.product([1, -1], repeat=2):
        def clock(sign):
            return np.diag(np.sqrt([(1+sign*contrast)/2, (1-sign*contrast)/2]))
        early = ring @ clock(s) @ ring @ clock(r)
        continued = [m @ early for m in no_exchange]
        other = [heat_up @ early, heat_down @ early]
        for k in continued+other:
            load_total += k.conj().T @ k
        load_probs = [sum(np.linalg.norm(k)**2 for k in continued)/2,
                      np.linalg.norm(other[0])**2/2, np.linalg.norm(other[1])**2/2]
        pheat += load_probs
        for f in rates:
            rates[f] += sum(quality_rate(k, float(f)) for k in continued)
            before[f] += quality_rate(early, float(f))
        cap, probability = common_filter_cap(continued)
        state = early @ early.conj().T
        overlap = abs(state[0,1])**2 / (state[0,0].real * state[1,1].real)
        nu = c/np.sqrt((empty*c*c+1-empty)*(empty+(1-empty)*c*c))
        analytic = (1+nu*(1-overlap)/(1-nu*nu*overlap))/2
        assert abs(analytic-cap)<1e-12
        branches[f"{r:+d},{s:+d}"] = {
            "p_zero_positive_negative": load_probs,
            "two_detailed_nochange_rows_exact_rates": [quality_rate(k, 1) for k in continued],
            "coarse_zero_heat_best_conditional_overlap": cap,
            "clock_branch_row_overlap_squared": overlap,
            "one_maximizer_joint_acceptance": probability}
    assert np.linalg.norm(load_total-identities) < 1e-12
    assert abs(sum(pheat)-1)<1e-12
    fmax = max(b["coarse_zero_heat_best_conditional_overlap"] for b in branches.values())
    ell = 0.1
    actual_f = 0.99
    worst_h, worst_c = 0.76, 0.51
    calcap = (1+worst_c/np.sqrt(worst_c**2+worst_h*(1-worst_h)*(1-worst_c**2)**2))/2
    return short({"resolved_per_row_F_at_least": rates, "before_load_per_row_F_at_least": before,
                  "universal_zero_heat_cap_over_any_invertible_early_branch": (1+nu)/2,
                  "universal_cap_with_window_h_074_076_c_049_051": calcap,
                  "example_all_start_nonblind_bound_with_0001_absolute_p_and_B_errors": (0.098-calcap*0.101)/(1-calcap),
                  "zero_plus_minus_ready_rates": list(pheat), "branches": branches,
                  "largest_blind_cap_across_early_pages": fmax,
                  "accepted_fraction_outside_blind_for_F_0p99": (actual_f-fmax)/(1-fmax),
                  "all_ready_weight_outside_for_p_0p1_F_0p99": ell*(actual_f-fmax)/(1-fmax)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    file = Path(__file__).with_name("independent_results.json")
    payload = (json.dumps(calculate(), indent=2, allow_nan=False) + "\n").encode()
    if args.check or file.exists():
        if file.read_bytes() != payload:
            raise SystemExit("independent results differ")
    else:
        with file.open("xb") as out:
            out.write(payload)
    print("2407 independent", hashlib.sha256(payload).hexdigest()[:12])
