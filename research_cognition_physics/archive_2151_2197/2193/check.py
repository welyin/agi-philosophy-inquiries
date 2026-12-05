"""Determine which correlations the two actual d=1 thermal stations can see."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
OLD = json.loads((HERE / CFG["source"]).read_text(encoding="utf8"))
sys.dont_write_bytecode = True
native_swap = runpy.run_path(str(HERE.parent/"2192"/"check.py"))["swap_pop"]
F = Fraction
LOCAL = [F(x, 25) for x in CFG["single_station_AB_weights_in_25"]]


def same(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-12)


def read_rows(alpha, tau, fine):
    rows = []
    for b in (0, 1):
        for c in (0, 1):
            row = []
            for initial in range(4):
                a, initial_b = divmod(initial, 2)
                p = (1-tau)*b+tau*(alpha+(1-alpha)*a)
                row.append((p if c else 1-p) if initial_b == b else F(0))
            rows.append(row)
    if fine:
        return rows
    return [rows[2], [x+y for x, y in zip(rows[0], rows[3])], rows[1]]


def product_rows(left, right):
    return [[i*j for i in x for j in y] for x in left for y in right]


def exact_rank(rows):
    basis = {}
    for raw in rows:
        v = [F(x) for x in raw]
        for i in sorted(basis):
            k = v[i]
            if k:
                v = [a-k*b for a, b in zip(v, basis[i])]
        pivot = next((i for i, x in enumerate(v) if x), None)
        if pivot is not None:
            basis[pivot] = [x/v[pivot] for x in v]
    return len(basis)


def classical():
    a0 = F(CFG["native_preparation_transfer"])
    tau = F(CFG["native_thermal_transfer"])
    fine = read_rows(a0, tau, True)
    m = np.asarray(fine, dtype=float)
    assert exact_rank(product_rows(fine, fine)) == 16
    inv_norm = np.linalg.norm(np.linalg.inv(m), ord=1)
    same(inv_norm, 19/5)
    # Verify the analytic readout on the original L,A,B with the actual L full.
    nb = np.diag([0., 1.])
    total = np.kron(np.eye(2), native_swap(float(tau))) @ np.kron(native_swap(float(a0)), np.eye(2))
    for b in (0, 1):
        pb = np.kron(np.eye(4), nb if b else np.eye(2)-nb)
        for c in (0, 1):
            pc = np.kron(np.eye(4), nb if c else np.eye(2)-nb)
            e = (pb @ total.conj().T @ pc @ total @ pb)[4:, 4:]
            same(e, np.diag(m[2*b+c]))
    x, y = [1, 0, 0, -1], [0, 0, 1, -1]
    perturb = [xi*yj-yi*xj for xi, yi in zip(x, y) for xj, yj in zip(x, y)]
    product = [i*j for i in LOCAL for j in LOCAL]
    scale = F(4, 625)
    joint = [[s + sign*scale*h for s, h in zip(product, perturb)] for sign in (-1, 0, 1)]
    assert all(min(t) >= 0 and sum(t) == 1 for t in joint)
    assert min(joint[0]) == min(joint[-1]) == 0
    def val(row, prob):
        return sum(i*j for i, j in zip(row, prob))
    equal_rows = []
    for a in (F(0), a0, F(1)):
        coarse = read_rows(a, tau, False)
        equal_rows += product_rows(coarse, coarse)
    assert all(val(row, perturb) == 0 for row in equal_rows)
    straight_rank = exact_rank(equal_rows)
    cross = product_rows(read_rows(F(1), F(1), False), read_rows(F(0), F(1), False))
    assert (straight_rank, exact_rank(equal_rows+cross)) == (15, 16)
    crossed = [val(cross[-1], p) for p in joint]
    native_plus = product_rows(read_rows(a0, tau, False), read_rows(a0, tau, False))[-1]
    assert [val(native_plus, p) for p in joint] == [F(4, 225)]*3
    assert crossed == [F(i, 625) for i in (76, 80, 84)]
    threshold_gap = float(scale/2)
    n = math.ceil(math.log(1/CFG["one_sided_mistake"])/(2*threshold_gap**2))
    return {"full_TPM_joint_rank": 16, "all_equal_settings_coarse_joint_rank": straight_rank,
            "equal_plus_one_crossed_rank": 16, "native_inverse_L1_norm": "19/5",
            "joint_inverse_L1_bound": "361/25", "native_double_up_for_3_models": "4/225",
            "crossed_double_up_numerators_over_625": [int(625*i) for i in crossed],
            "sufficient_accepted_d1_trials_independent_per_one_sided_holdout": n,
            "expected_all_original_inputs_for_n_d1_trials_at_this_setting":
                round(n/OLD["source_abs_imbalance_0_1_2_3_all_ready"][1])}


def exchange(theta):
    u = np.eye(4, dtype=complex)
    c, s = math.cos(theta), -1j*math.sin(theta)
    u[np.ix_([1, 2], [1, 2])] = [[c, s], [s, c]]
    return u


def quantum():
    pi = np.array(list(map(float, LOCAL)))
    independent = np.diag(np.outer(pi, pi).ravel())
    initial = []
    for s in (0, 1):
        prob = np.array([pi[0], 0., 0., pi[3]])
        prob[1+s] = pi[1]+pi[2]
        initial.append(np.diag(prob))
    u = exchange(math.pi/4)
    same(u, native_swap(.5))
    ready = [u@r@u.conj().T for r in initial]
    nb = np.diag([0., 1., 0., 1.])
    effects = [v.conj().T@nb@v for v in (u, exchange(3*math.pi/4))]
    current = effects[0]-effects[1]
    same(current@current, np.diag([0., 1., 1., 0.]))
    out = {}
    for key, transform in (("common_flip", 0), ("opposite_flip", 1), ("independent", 2)):
        state = (independent if transform == 2 else
                 sum(np.kron(ready[s], ready[s^transform]) for s in (0, 1))/2)
        same(state.diagonal(), independent.diagonal())
        same(np.trace(state.reshape(4,4,4,4), axis1=1, axis2=3), np.diag(pi))
        same(np.trace(state.reshape(4,4,4,4), axis1=0, axis2=2), np.diag(pi))
        grid = np.array([[np.trace(state@np.kron(e, f)).real for f in effects] for e in effects])
        contrast = grid[0,0]-grid[0,1]-grid[1,0]+grid[1,1]
        same(contrast, np.trace(state@np.kron(current, current)))
        out[key] = {"one_full_BB_read_numerator_over_625": round(grid[0,0]*625),
                    "four_setting_contrast_numerator_over_625": round(contrast*625)}
    assert [out[k]["four_setting_contrast_numerator_over_625"]
            for k in ("common_flip", "independent", "opposite_flip")] == [64, 0, -64]
    assert out["common_flip"]["one_full_BB_read_numerator_over_625"] == 41
    assert out["opposite_flip"]["one_full_BB_read_numerator_over_625"] == 9
    assert out["independent"]["one_full_BB_read_numerator_over_625"] == 25
    # Coherence between local-number 0 and 2 is silent even without the early read.
    invisible = independent.astype(complex)
    invisible[3, 12] = invisible[12, 3] = 16/625
    assert np.linalg.eigvalsh(invisible)[0] >= -1e-14
    local_n = np.array([0, 1, 1, 2])
    local_numbers = [(a,b) for a in local_n for b in local_n]
    averaged = np.array([[invisible[i,j] if n == m else 0
                          for j, m in enumerate(local_numbers)] for i, n in enumerate(local_numbers)])
    same(averaged, independent)
    return {"max_abs_contrast_given_product_populations": "64/625", "readouts": out,
            "invisible_cross_local_number_coherence_distance_from_product": "16/625"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps({"round": 2193, "classical": classical(), "quantum": quantum()},
                       ensure_ascii=False, indent=2)+"\n").encode("utf8")
    dest = HERE/"results.json"
    if args.check:
        if dest.read_bytes() != data:
            raise SystemExit("Saved output differs from recalculation")
    else:
        dest.write_bytes(data)
    print("2193 main", hashlib.sha256(data).hexdigest()[:12])

