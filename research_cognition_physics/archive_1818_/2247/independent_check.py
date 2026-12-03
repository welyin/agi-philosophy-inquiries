"""Four physical spin sites, an inserted swap, and the charged midpoint witness."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def inner(v, w):
    return sum(a.conjugate()*b for a, b in zip(v, w))


def linear(v, x, w, y):
    return [x*a+y*b for a, b in zip(v, w)]


def unit(v):
    n = math.sqrt(inner(v, v).real)
    return [a/n for a in v]


def swap(v, a, b):
    out = [0j]*16
    for i, amp in enumerate(v):
        word = list(f"{i:04b}")
        word[a], word[b] = word[b], word[a]
        out[int("".join(word), 2)] += amp
    return out


def j_squared(v):
    parts = [swap(v, a, b) for a, b in itertools.combinations(range(4), 2)]
    return [sum(items) for items in zip(*parts)]


def pulse(v, a, b, theta):
    return linear(v, math.cos(theta), swap(v, a, b), 1j*math.sin(theta))


def midpoint_overlap_test():
    # Saturate the arbitrary-two-copy bound u/2 with an antisymmetric state
    # mixed with |00>; also try fixed complex pure states with sector coherence.
    singlet = [0j, 1/math.sqrt(2), -1/math.sqrt(2), 0j]
    samples = [unit([1, 2j, 1-3j, -2]), unit([3j, 4, -1j, 2-1j]), singlet]
    for psi in samples:
        u = abs(inner(singlet, psi))**2
        rho = [[0j for _ in range(2)] for _ in range(2)]
        for x, y, k in itertools.product(range(2), repeat=3):
            rho[x][y] += (psi[2*x+k]*psi[2*y+k].conjugate()
                          + psi[2*k+x]*psi[2*k+y].conjugate())/2
        norm = math.sqrt((rho[0][0].real-rho[1][1].real)**2+4*abs(rho[0][1])**2)
        assert (1-norm)/2 >= u/2-1e-12
    u = .375
    # The triplet |00> has smallest one-body population zero.
    lam_min = (1-u)*0+u/2
    return round(lam_min, 8)


def compute():
    v = [0j]*16
    v[0b0110] = 1
    temp = linear(j_squared(v), 1, v, -6)
    proj = [a/12 for a in linear(j_squared(temp), 1, temp, -2)]
    norm = inner(proj, proj).real
    assert math.isclose(norm, 1/3)
    s = unit(proj)
    ps = swap(s, 0, 1)
    minus_component = linear(ps, .5, swap(ps, 1, 2), -.5)
    neg_prob = inner(minus_component, minus_component).real
    assert math.isclose(neg_prob, .75)
    t = unit(minus_component)
    theta = math.atan(math.sqrt(2))
    out = {}
    for name, state, stage_supply in (("early_w9_h2", s, norm), ("late_w11_h0", t, norm*neg_prob)):
        supply = stage_supply/2
        expected = {}
        for label, changed in (
            ("one_exchange", swap(state, 0, 1)),
            ("two_pulses_T", pulse(pulse(state, 0, 1, -theta), 0, 2, theta))):
            assert math.isclose(inner(changed, changed).real, 1)
            overlap = abs(inner(state, changed))
            u = (1-overlap*overlap)/2
            assert math.isclose(u, .375 if label == "one_exchange" else .5)
            expected[label] = {
                "same_line_probability": round(overlap**2, 9),
                "largest_one_line_mean_acceptance_if_single_K": round((1+overlap)/2, 9),
                "true_midpoint_pair_antisymmetry_if_preserved": round(u, 9),
                "all_two_ready_root_antisymmetry_fixed_warehouses": round(u*supply**2, 10),
                "extra_positive_charge_failure_when_wrong_line_costs_three": round(1-overlap**2, 9)}
        out[name] = {"one_source_supply_including_j0": round(supply, 9), "settings": expected}
    return {"two_fixed_stock_contexts": out,
            "arbitrary_correlated_pair_minimum_mean_eigenvalue_at_u_3over8_sharp":
                midpoint_overlap_test(),
            "midpoint_reset_to_same_line_antisymmetry": 0,
            "conditional_end_to_end_Bell_after_hidden_swap_and_inverse": 1,
            "units": "One root is an independently supplied 8-leaf tree plus the stipulated stock and contact; j=0 independently with probability 1/2. Pair yields assume independent roots, ideal transfers, calibrated openings and an identified charge."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(compute(), indent=2, ensure_ascii=False)+"\n").encode()
    path = HERE / "independent_results.json"
    if args.check:
        if path.read_bytes() != payload:
            raise SystemExit("2247 independent results differ")
    else:
        path.write_bytes(payload)
    print("2247 independent verified", hashlib.sha256(payload).hexdigest()[:12])
