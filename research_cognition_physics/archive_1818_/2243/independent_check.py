"""Polarity control and endpoint identifiability for planar Luke transport."""
import argparse
import hashlib
import itertools
import json
from fractions import Fraction as F
from math import ceil, floor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def polarity_check():
    # Ponce et al., accepted PRD 101, 031101, p. 4. First two in percent.
    # Only the ratio of the two published surface entries is used.
    rows = [(0.132, 0.023), (0.113, 0.022), (0.087, 0.001), (0.101, 0.007)]
    pos_bulk, neg_bulk, pos_surface, neg_surface = (p for p, _ in rows)
    pred = pos_bulk * neg_surface / pos_surface
    corners = itertools.product(*[(p-d, p+d) for p, d in rows])
    residuals = [b-a*d/c for a, b, c, d in corners]
    return {
        "held_negative_bulk_percent": neg_bulk,
        "predicted_negative_bulk_percent_common_scale": pred,
        "observed_minus_predicted_percentage_points": neg_bulk-pred,
        "rectangle_residual_percentage_points": [min(residuals), max(residuals)],
        "surface_over_bulk_negative_to_positive_cross_ratio": pred/neg_bulk,
    }


def arrivals_from_work(n, x0, clearance, w_lo, w_hi):
    """Exact interval intersection, w in units e|V|, 0<clearance<=1-x0."""
    assert 0 <= x0 < 1 and 0 < clearance <= 1-x0 and w_lo <= w_hi
    k_min = max(0, ceil((w_lo - n*(1-clearance))/clearance))
    k_max = min(n, floor((w_hi - n*x0)/(1-x0)))
    return list(range(k_min, k_max+1))


def interval_length(left, right, stop):
    return max(F(0), min(right,stop)-left)


def gated_charge(endpoints, x0, left, right):
    # Common speed v for the long carriers. t measured in d/v. Short carriers
    # have completed their common trajectory before the gate in this example.
    return sum(interval_length(left, right, x-x0) for x in endpoints)


def transport_check():
    x0, clearance = F(1,8), F(1,4)
    stop_a, stop_b = (F(1),F(1,4)), (F(1,2),F(3,4))
    w = sum(stop_a)
    assert w == sum(stop_b) == F(5,4)
    assert all(sum(x-x0 for x in row)+2*x0 == w for row in (stop_a,stop_b))
    actions = [sum(x == 1 for x in row) for row in (stop_a,stop_b)]
    assert actions == [1,0]
    # Independently enumerate all sets on a fine rational grid. For the
    # continuous equality bound the remaining positions may all be equal.
    levels = [F(i,16) for i in range(2,13)] + [F(1)]
    for n in range(1,5):
        observed = {}
        for row in itertools.combinations_with_replacement(levels, n):
            observed.setdefault(sum(row),set()).add(row.count(F(1)))
        for word, counts in observed.items():
            assert sorted(counts) == arrivals_from_work(n, x0, clearance, word, word)

    start, end, jitter = F(11,16), F(13,16), F(1,32)
    nominal = [gated_charge(row,x0,start,end) for row in (stop_a,stop_b)]
    noisy = [gated_charge(stop_a,x0,start+i,end+j)-gated_charge(stop_b,x0,start+i,end+j)
             for i,j in itertools.product((-jitter,jitter),repeat=2)]
    assert nominal == [F(1,8),F(0)] and min(noisy)==F(1,16)
    return {
        "origin": str(x0), "trap_clearance_below_far_face": str(clearance),
        "endpoint_examples": [[str(x) for x in row] for row in (stop_a,stop_b)],
        "terminal_far_face_arrivals": actions,
        "common_work_in_e_absV": str(w),
        "work_at_140V_eV": float(140*w),
        "full_induced_charge_magnitude_in_e": str(w),
        "nominal_late_induced_charge_in_e": [str(x) for x in nominal],
        "late_difference_independent_edge_jitter_in_e": [str(min(noisy)),str(max(noisy))],
        "possible_k_at_w_5_over_4": arrivals_from_work(2,x0,clearance,w,w),
        "possible_k_at_w_1p60_pm_0p02": arrivals_from_work(2,x0,clearance,F(158,100),F(162,100)),
        "possible_k_at_w_1p99_pm_0p02": arrivals_from_work(2,x0,clearance,F(197,100),F(201,100)),
    }


def run():
    results = {"round":2243, "polarity":polarity_check(), "arrival_count":transport_check()}
    fields = results["polarity"]
    for key, val in fields.items():
        fields[key] = [round(x,10) for x in val] if isinstance(val,list) else round(val,10)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    output = (json.dumps(run(), indent=2)+"\n").encode()
    target = HERE/"independent_results.json"
    if parser.parse_args().check:
        if target.read_bytes() != output:
            raise SystemExit("2243 independent mismatch")
    else:
        target.write_bytes(output)
    print("2243 independent verified", hashlib.sha256(output).hexdigest()[:12])
