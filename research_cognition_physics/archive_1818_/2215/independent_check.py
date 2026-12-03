"""Two timestamped records from the 2199 spin/store circuit, with local energy references."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def check_close(x, y):
    np.testing.assert_allclose(x, y, atol=4e-13, rtol=3e-13)


def original_material():
    path = HERE.parent / "2199" / "check.py"
    spec = importlib.util.spec_from_file_location("spin_store_2199", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, module.load_source(json.loads((path.parent / "inputs.json").read_bytes()))


def conjugate(unitary, rho):
    return unitary @ rho @ unitary.conj().T


def make_circuit():
    old, (rotate, source, _, alpha) = original_material()
    eye = np.eye(2)
    n_a = np.repeat([0, 0, 1, 1], 3)
    n_b = np.repeat([0, 1, 0, 1], 3)
    bank = np.tile(np.arange(3), 4)
    energy = 500*n_a + 125*n_b + 375*bank
    source_z = np.diag(1 - 2*n_a)
    half = rotate(np.pi / 4)
    source_x = half @ source_z @ half.T
    active = np.diag(np.isin(np.arange(12), [4, 5, 6, 7]).astype(float))
    ready = active @ source @ active  # trace uses the preselection denominator
    lam = np.trace(ready).real
    carbon = half.T @ np.diag(n_b) @ half
    # Local |D,R>=|0,1>, |1,0> form the two logical letters.
    pair = np.eye(4)[:, [1, 2]]
    x = np.array([[0., 1.], [1., 0.]])
    z = np.diag([1., -1.])
    local_x = pair @ x @ pair.T
    local_number = np.diag([0., 1., 1., 2.])
    check_close(local_x @ local_number, local_number @ local_x)
    check_close(pair.T @ np.kron(z, eye) @ pair, z)
    check_close(pair.T @ local_x @ pair, x)
    for gate in (source_z, source_x, half):
        check_close(np.diag(energy) @ gate, gate @ np.diag(energy))
    visit = old.control(source_x, 1) @ old.control(source_z, 0)
    plus = np.ones(4) / 2
    initial = np.kron(ready, np.outer(plus, plus))
    halfway = conjugate(visit, initial)
    final = conjugate(visit, halfway)
    shared_z = np.kron(source_z, np.eye(4))
    data_z = np.kron(np.eye(12), np.kron(eye, z))
    k = np.kron(z, x)
    effects = [[np.kron(b, (np.eye(4) + sign*k)/2)
                for sign in (1, -1)] for b in (np.eye(12) - carbon, carbon)]

    def frequency_tables(visibility):
        e = (1 - visibility)/2
        common = conjugate(visit, (1-e)*halfway + e*conjugate(shared_z, halfway))
        one = (1-e)*final + e*conjugate(shared_z, final)
        split = (1-e)*one + e*conjugate(data_z, one)
        def table(state):
            return np.array([[np.trace(op @ state).real for op in row] for row in effects])
        return table(common), table(split)
    return lam, alpha, frequency_tables


def odds(table):
    return table[1, 0]*table[0, 1]/(table[1, 1]*table[0, 0])


def clean(value):
    return round(float(value), 12)


def packed(table):
    return [[clean(x) for x in row] for row in table]


def calculate():
    lam, alpha, tables = make_circuit()
    h0, h1 = lam/2 + alpha, lam/2 - alpha
    ratios = []
    for v in (0, .3, .6, .92):
        shared, split = tables(v)
        e = (1-v)/2
        target = np.array([[(1-e)*h1, e*h0], [(1-e)*h0, e*h1]])
        check_close(shared, target)
        check_close(split, np.outer(target.sum(axis=1), target.sum(axis=0))/lam)
        for table in (shared, split):
            independent_local_efficiencies = np.outer([.81, .72], [.84, .65])
            check_close(odds(table * independent_local_efficiencies), odds(table))
        ratios.append({"v": v, "shared_cross_product_ratio": clean(odds(shared)),
                       "independent_cross_product_ratio": clean(odds(split)),
                       "tagged_mismatch_shared": clean(shared[0,1]+shared[1,0]),
                       "tagged_mismatch_independent": clean(split[0,1]+split[1,0])})
    shared, split = tables(.6)
    delta = np.abs(shared - split).sum()/2
    overlap = np.minimum(shared, split)
    for table in (shared, split):
        filter_efficiency = overlap/table
        assert np.all((filter_efficiency >= 0) & (filter_efficiency <= 1))
        check_close(table * filter_efficiency, overlap)
    check_close(overlap.sum(), lam - delta)
    return {"rows": ["carbon_0", "carbon_1"], "columns": ["K_plus", "K_minus"],
            "weight_of_public_active_sector": clean(lam), "v_0p6_shared": packed(shared),
            "v_0p6_independent": packed(split), "unchanged_spectator_mass": clean(1-lam),
            "visibility_sweep_raw_source_denominator": ratios,
            "multiplicative_nonfactorization_disjoint_if_bound_strictly_below": clean(h1/h0),
            "v_0p6_total_variation_per_original": clean(delta),
            "v_0p6_max_common_subtable": packed(overlap),
            "v_0p6_max_equal_detected_mass_from_active_per_original": clean(overlap.sum()),
            "v_0p6_max_equal_coverage_conditional_on_active": clean(overlap.sum()/lam),
            "v_0p6_max_equal_coverage_all_original_with_spectators": clean(1 - delta)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = calculate()
    if parser.parse_args().check:
        assert result == json.loads((HERE / "independent_results.json").read_bytes())
        digest = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
        print("2215 local energetic partner readout and sharp receipt coverage PASS", digest[:12])
    else:
        print(json.dumps(result, indent=2))
