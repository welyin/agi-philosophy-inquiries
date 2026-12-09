"""Bound two frozen quantum scatterers on a common, partially observed preparation."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
SCALE = CONFIG["scale"]


def read_parent(key, exact=False):
    raw = (HERE / CONFIG[key]).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == CONFIG[key + "_sha256_lf"]
    return json.loads(raw, parse_float=Fraction if exact else float)


def material_matrix(states):
    bit_rows = [row for row in itertools.product((0, 1), repeat=9)
                if not any(a * b for a, b in zip(row, row[1:]))]
    d = np.array(bit_rows, dtype=np.int64)
    assert len(d) == 89
    for bits, record in zip(d, states, strict=True):
        assert [i - 4 for i in np.flatnonzero(bits)] == record["bonds"]
    left = np.pad(d, ((0, 0), (0, 1)))
    right = np.pad(d, ((0, 0), (1, 0)))
    n = 1 + left - right
    q = 1 - left - right
    correlations = [np.sum(q[:, :10-lag] * q[:, lag:], axis=1) for lag in range(9)]
    return np.vstack([np.ones(89, dtype=np.int64), n.T, *correlations])


def independent_columns(mat, ordered):
    selected = []
    for j in ordered:
        trial = selected + [int(j)]
        if np.linalg.matrix_rank(mat[:, trial]) > len(selected):
            selected = trial
        if len(selected) == mat.shape[0]:
            break
    return selected


def initial_basis(W, witness):
    den, counts = witness
    p = np.zeros(W.shape[1])
    for i, count in counts:
        p[i] = count / den
    while True:
        support = np.flatnonzero(p > 1e-10)
        if np.linalg.matrix_rank(W[:, support]) == len(support):
            break
        null = np.linalg.svd(W[:, support], full_matrices=True)[2][-1]
        if max(null) < 1e-9:
            null = -null
        positive = null > 1e-9
        p[support] -= min(p[support][positive] / null[positive]) * null
    basis = independent_columns(W, [*support, *range(W.shape[1])])
    assert len(basis) == len(W)
    return basis


def minimize(W, b, cost, basis):
    """Bland pivots find a candidate; integer certificates below decide validity."""
    basis = list(basis)
    for _ in range(5000):
        B = W[:, basis]
        x = np.linalg.solve(B, b)
        y = np.linalg.solve(B.T, cost[basis])
        assert min(x) > -1e-8
        reduced = cost - W.T @ y
        reduced[basis] = 0
        candidates = np.flatnonzero(reduced < -1e-9)
        if not len(candidates):
            return basis, x, y
        entering = candidates[0]
        direction = np.linalg.solve(B, W[:, entering])
        valid = np.flatnonzero(direction > 1e-9)
        ratios = np.maximum(0, x[valid]) / direction[valid]
        ties = valid[np.abs(ratios - min(ratios)) < 1e-9]
        leaving = min(ties, key=lambda i: basis[i])
        basis[leaving] = int(entering)
    raise RuntimeError("pivot limit reached")


def certify(A, kept, rhs, den, cost, floor_cost, basis, x, dual):
    weights = [Fraction(float(v)).limit_denominator(3_000_000) for v in x]
    common = math.lcm(*(w.denominator for w in weights))
    counts = np.array([int(w * common) for w in weights], dtype=np.int64)
    assert min(counts) >= 0 and sum(counts) == common
    assert np.array_equal((A[:, basis] @ counts) * den, rhs * common)
    Y = np.rint(dual * SCALE).astype(np.int64)
    slack_min = int(min(floor_cost - A[kept].T @ Y))
    lower = Fraction(int(rhs[kept] @ Y) + den * slack_min, den * SCALE)
    upper = sum((cost[i] * int(w) for i, w in zip(basis, counts)), Fraction()) / common
    assert lower <= upper and upper - lower < Fraction(1, 1000000)
    witness = {"counts_den":common, "counts":[[i,int(w)] for i,w in sorted(zip(basis,counts)) if w],
               "Y":Y.tolist(), "shift":slack_min}
    return lower, upper, witness


def data_costs(states):
    values = {}
    for name in ("collective", "segmented"):
        entries = [state[name + "_T_and_gap"] for state in states]
        values[name + "_T"] = [Fraction(t) for t, gap in entries]
        values[name + "_loss"] = [Fraction(t) * Fraction(gap) for t, gap in entries]
    return values


def verify_saved_certs(certificates, A, kept, rhs, den, costs):
    for name, sign in (("collective_T", 1), ("segmented_T", -1)):
        cert = certificates[name]
        sparse = cert["counts"]
        basis, counts = np.array(sparse, dtype=np.int64).T
        common = cert["counts_den"]
        assert min(counts) >= 0 and sum(counts) == common
        assert np.array_equal((A[:, basis] @ counts) * den, rhs * common)
        Y = np.array(cert["Y"], dtype=np.int64)
        cost, _, floor_cost = costs[name, sign]
        assert min(floor_cost-A[kept].T @ Y) >= cert["shift"]
        low = Fraction(int(rhs[kept] @ Y) + den*cert["shift"], den*SCALE)
        high = sum((cost[i] * int(w) for i,w in zip(basis,counts)),Fraction()) / common
        assert 0 <= high-low < Fraction(1,1000000)


def run():
    material = read_parent("material")
    states = read_parent("source", exact=True)["all_89"]
    A = material_matrix(states)
    kept = independent_columns(A.T, range(len(A)))
    assert len(kept) == 17
    W = A[kept].astype(float)
    signed_costs = {}
    for name, values in data_costs(states).items():
        for sign in (1, -1):
            cost = [sign * v for v in values]
            signed_costs[name, sign] = (cost, np.array(cost, dtype=float),
                                         np.array([math.floor(SCALE * v) for v in cost], dtype=np.int64))
    rows, conflicts, certificates, largest_width = {}, {}, {}, Fraction(0)
    for row, bg, time, den, site, corr in material["positive"]:
        rhs = np.array([den, *site, *corr], dtype=np.int64)
        key = str(row)
        if key not in material["row_witnesses"]:
            mean_D = sum((i+1) * (den-n) for i,n in enumerate(site))
            defect = Fraction(2 * mean_D - (10 * den - corr[0]), 2 * den)
            assert defect
            conflicts[key] = float(defect)
            continue
        initial = initial_basis(W, material["row_witnesses"][key])
        record = {"chi":bg, "time":time, "density_and_distance_den":den}
        for (name, sign), (cost, cost_float, floored) in signed_costs.items():
            basis, x, y = minimize(W, rhs[kept] / den, cost_float, initial)
            lo, hi, cert = certify(A, kept, rhs, den, cost, floored, basis, x, y)
            largest_width = max(largest_width, hi-lo)
            record[name, sign] = (lo, hi)
            if row == CONFIG["selected_for_certificate"] and (name,sign) in (
                    ("collective_T",1),("segmented_T",-1)):
                certificates[name] = cert
        rows[row] = record
    assert len(rows) == 76 and sorted(conflicts) == ["12","6"]
    result = {"observed_features_in_dual":kept,"incompatible_D_from_sites_minus_D_from_C0":conflicts,
              "accepted_input_rows":len(rows),"highest_primal_dual_gap":float(largest_width)}
    selected = set()
    for kind in ("T","loss"):
        a, b = "collective_" + kind, "segmented_" + kind
        margins = {j:v[a,1][0] + v[b,-1][0] for j,v in rows.items()}
        overlapping = [j for j,v in rows.items() if
                       v[a,1][1] <= -v[b,-1][1] and v[b,1][1] <= -v[a,-1][1]]
        assert sum(g > 0 for g in margins.values()) + len(overlapping) == len(rows)
        j = min(margins, key=margins.get)
        selected.add(j)
        selected.update(overlapping)
        collective_min = min(rows, key=lambda i:rows[i][a,1][0])
        segmented_max = min(rows, key=lambda i:rows[i][b,-1][0])
        result[kind] = {"strict_collective_above_segmented":sum(g>0 for g in margins.values()),
                        "overlap_rows":overlapping, "smallest_same_row_margin":float(margins[j]),
                        "smallest_margin_row":j,
                        "all_rows_collective_min":[collective_min,float(rows[collective_min][a,1][0])],
                        "all_rows_segmented_max":[segmented_max,float(-rows[segmented_max][b,-1][0])]}
    result["selected_rows"] = {}
    for j in sorted(selected):
        record = rows[j]
        values = {k:record[k] for k in ("chi","time","density_and_distance_den")}
        for name in data_costs(states):
            values[name] = [float(record[name,1][0]),float(-record[name,-1][0])]
        result["selected_rows"][str(j)] = values
    result["row10_endpoint_certificates"] = certificates
    # The physically attainable answers are bounded by these outward-rounded constants.
    assert all(v["collective_T",1][0] > Fraction(1,2) > -v["segmented_T",-1][0]
               for v in rows.values())
    selected_row = next(v for v in material["positive"] if v[0] == CONFIG["selected_for_certificate"])
    _, _, _, den, site, corr = selected_row
    rhs = np.array([den,*site,*corr],dtype=np.int64)
    verify_saved_certs(certificates, A, kept, rhs, den, signed_costs)
    if (HERE / "results.json").is_file():
        saved = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        verify_saved_certs(saved["row10_endpoint_certificates"], A, kept, rhs, den, signed_costs)

    # An unidentified atom distribution is common under randomized hardware assignment.
    # The difference of its two potential means is a distinct, paired estimand.
    overlap_rows = result["loss"]["overlap_rows"]
    paired = {}
    for row, _, _, den, site, corr in material["positive"]:
        if row not in overlap_rows:
            continue
        rhs = np.array([den,*site,*corr],dtype=np.int64)
        initial = initial_basis(W,material["row_witnesses"][str(row)])
        diff = [a-b for a,b in zip(signed_costs["collective_loss",1][0],
                                    signed_costs["segmented_loss",1][0])]
        limits = []
        for sign in (1,-1):
            cost = [sign*v for v in diff]
            z = np.array(cost,dtype=float)
            floors = np.array([math.floor(SCALE*v) for v in cost],dtype=np.int64)
            basis, x, y = minimize(W,rhs[kept]/den,z,initial)
            lo, _, _ = certify(A,kept,rhs,den,cost,floors,basis,x,y)
            limits.append(float(sign*lo))
        paired[str(row)] = limits
    result["same_distribution_loss_difference_in_overlap_rows_Hz"] = paired
    return result


def clean(value):
    if isinstance(value, dict):
        return {key:clean(val) for key,val in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return round(value, 8) if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true", help="verify existing evidence (default)")
    args = parser.parse_args()
    result = clean(run())
    target = HERE / "results.json"
    if args.write:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",encoding="utf-8")
    else:
        previous = json.loads(target.read_text(encoding="utf-8"))
        # Distinct valid bases may certify the same endpoints on different BLAS implementations.
        for obj in (previous,result):
            obj.pop("row10_endpoint_certificates")
            obj.pop("highest_primal_dual_gap")
        assert previous == result
    print("3867: 76 feasible preparations, two retained conflicts, 608 marginal and two paired optima")
