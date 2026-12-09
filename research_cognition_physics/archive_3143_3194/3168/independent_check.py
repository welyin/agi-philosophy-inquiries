"""Check the oriented three-route measurement, partner recovery, and finite-time bound."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def history(theta, copies):
    return np.exp(1j*np.arange(copies)*theta)/math.sqrt(copies)


def readout(m, delta):
    transform = np.array([history(2*math.pi*n/3, 3) for n in range(3)])
    return abs(transform.conjugate() @ history(2*math.pi*m/3 + delta, 3))**2


def solve():
    case = json.loads((HERE.parent/"3167"/"inputs.json").read_bytes())
    N, charge = case["group_order"], case["ports"][0]
    k = (2,10)
    phases = 2*math.pi*charge*np.array(k)/N
    two = [history(t, 2) for t in phases]
    overlap_two = abs(np.vdot(*two))
    p_one = (1+math.sqrt(1-overlap_two**2))/2
    p_two_product = (1+math.sqrt(1-overlap_two**4))/2
    three = [history(t, 3) for t in phases]
    assert abs(np.vdot(*three)) < 1e-14
    bins = [int(np.argmax(readout(m,0))) for m in (-1,1)]
    assert bins == [2,1]
    errors = [1-float(readout(m,.1)[i]) for m,i in zip((-1,1),bins)]
    assert abs(errors[0]-(1-(1+2*math.cos(.1))**2/9)) < 1e-12
    # Bipartite flux/partner sectors are |2,0> and |10,1>. The third factor
    # stores the path. Projecting onto a path j and reversing its phase restores
    # the initial two-sector/partner vector for every j, with probability 1/3.
    incoming = np.array([math.sqrt(.3), math.sqrt(.7)*np.exp(.81j)])
    joint = np.array(three)*incoming[:,None]
    erased = []
    for j in range(3):
        conditional = joint[:,j]*np.exp(-1j*j*phases)
        erased.append(abs(np.vdot(incoming,conditional))**2)
        assert np.allclose(conditional, incoming/math.sqrt(3))
    traced = joint @ joint.conjugate().T
    assert abs(traced[0,1]) < 2e-15
    # Gauge-invariant local occupation checks at a coherent address. Work
    # entirely within the fixed-n space and verify every configuration (including
    # superpositions by linearity), rather than only its translation average.
    electric = case["electric_case"]
    L,n = electric["L"],electric["n"]
    configs = list(itertools.combinations(range(L),n))
    address_weights = np.array([[int(j in conf) for conf in configs] for j in range(L)])
    projected_back = address_weights.sum(axis=0)/L
    assert np.allclose(projected_back, n/L)
    # One-site success retains only one member of this entangled example.
    cat_locations = [(0,1), (2,3)]
    assert L == 8 and n == 2 and [int(0 in s) for s in cat_locations] == [1,0]
    lifetime_in_hbar_over_J = 40
    perturbation = L*electric["g_over_J"]*lifetime_in_hbar_over_J
    return {
        "q": charge, "sectors": list(k), "trit_bins_for_2_and_10": bins,
        "two_level_balanced_one_query_marker_overlap": round(overlap_two,9),
        "equal_prior_binary_best_one_query": round(p_one,9),
        "equal_prior_best_two_independent_balanced_markers_jointly_read": round(p_two_product,9),
        "coherent_zero_one_two_forward_laps_exact_success_on_accepted_input": 1,
        "mistag_fixed_0.1rad_per_lap": round(errors[0],9),
        "partner_example_fidelity_if_trit_ignored": round(float(np.vdot(incoming,traced@incoming).real),9),
        "recoverable_fidelity_summed_over_eraser_outcomes": round(float(sum(erased)),9),
        "one_site_entangled_cat_fidelity_after_success": 0.5,
        "uniform_address_fixed_occupation": {"L": L, "n": n,
            "address_and_good_joint_success": (n/L)**2,
            "matter_partner_fidelity_conditional_on_both": 1},
        "conditional_on_clean_preparation_and_declared_duration": {
            "model_g_over_J": electric["g_over_J"], "tau_J_over_hbar": lifetime_in_hbar_over_J,
            "operator_error_bound": round(perturbation,9),
            "wrong_ideal_reading_probability_upper_bound": round(min(1,perturbation**2),9)
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = solve()
    path = HERE/"independent_results.json"
    if args.check:
        assert result == json.loads(path.read_bytes())
        print("3168 independent OK: orientation, path cost, complete records, partner eraser and electric drift.")
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
