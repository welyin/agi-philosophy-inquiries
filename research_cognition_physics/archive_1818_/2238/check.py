"""Infer the finite source contrasts accessible to the two actual transactions."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from math import sin

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
spec = spec_from_file_location("paid_rotor_transactions", HERE / CFG["source_program"])
source = module_from_spec(spec)
spec.loader.exec_module(source)


def endpoints(stock, initial_heat):
    possible = set()
    by_root = []
    for root in (0, 1):
        root_law = {}
        first, last = source.TREE.word(1, root)
        ready, rotor, work, radiation, _ = source.transaction(
            first, CFG["initial_rotor"], stock, CFG["initial_radiation"])
        assert ready
        for intermediate, heat, amplitude in source.contact(rotor, initial_heat, 0):
            paid, end, balance, received, _ = source.transaction(last, intermediate, work, radiation)
            assert paid and received == 14 and abs(amplitude) > 0
            signature = (end**2, balance, heat)
            possible.add(signature)
            root_law[signature] = abs(amplitude)**2
        by_root.append(root_law)
    if initial_heat < source.ACTIVE:
        no_jump = (1, stock-9, initial_heat)
        acting = 0 if initial_heat % 6 < 3 else 1
        assert np.isclose(by_root[1-acting][no_jump], 1)
        assert np.isclose(1-by_root[acting][no_jump], sin(source.ANGLE)**2)
    return possible


def rank_modulo(matrix, prime=101):
    a = matrix.copy() % prime
    pivot = 0
    for col in range(a.shape[1]):
        candidates = np.flatnonzero(a[pivot:, col])
        if not len(candidates):
            continue
        row = pivot + candidates[0]
        a[[pivot, row]] = a[[row, pivot]]
        a[pivot] = a[pivot] * pow(int(a[pivot, col]), -1, prime) % prime
        factors = a[pivot+1:, col].copy()
        a[pivot+1:] = (a[pivot+1:] - factors[:, None] * a[pivot]) % prime
        pivot += 1
    return pivot


def weights_for(key, training, last_w):
    sign, w, h = key
    if key in training:
        return {key: 1}
    coefficients = Counter()
    if sign == 1:
        terms = [(1, (1, w, 0)), (1, (1, 2, h)), (-1, (1, 2, 0))]
    else:
        if w == 2 or w > last_w - 4:
            terms = [(1, (-1, w, 0))]
        else:
            terms = [(1, (-1, 2, 0)), (1, (1, 4, 0)), (1, (1, 6, 0)),
                     (-1, (1, w+2, 0)), (-1, (1, w+4, 0))]
        if h:
            terms.extend([(1, (1, 2, 0)), (-1, (1, 2, h))])
    for coefficient, position in terms:
        coefficients[position] += coefficient
    return {position: c for position, c in coefficients.items() if c}


def solve():
    stocks = range(CFG["work_input_min"], source.THERM["work_top"]+1)
    work_bins = [n-9 for n in stocks]
    pairs = [h for h in range(source.ACTIVE) if h % 6 < 3]
    columns = [2, max(work_bins)+5, source.TOP+1]
    width = sum(columns)
    offsets = (0, columns[0], sum(columns[:2]))
    rows = {}
    for n, w in zip(stocks, work_bins, strict=True):
        for h in pairs:
            for sign in (1, -1):
                initial = h if sign == 1 else h+3
                before = (1, w, initial)
                after = (0, w+1-3*sign, initial+3*sign)
                assert set((before, after)) == endpoints(n, initial)
                v = np.zeros(width, dtype=int)
                for offset, left, right in zip(offsets, before, after, strict=True):
                    v[offset+left] += 1
                    v[offset+right] -= 1
                rows[sign, w, h] = v
        for initial in range(source.ACTIVE, source.TOP+1):
            assert endpoints(n, initial) == {(1, w, initial)}
    anchor = [(1, w, 0) for w in work_bins] + [(-1, 2, 0)]
    anchor += [(-1, w, 0) for w in work_bins[-4:]]
    anchor += [(1, 2, h) for h in pairs if h]
    selected = set(anchor)
    assert len(selected) == len(anchor) == rank_modulo(np.stack([rows[k] for k in anchor]))
    max_error = 0
    for key, row in rows.items():
        coefficients = weights_for(key, selected, max(work_bins))
        assert coefficients.keys() <= selected
        assert np.array_equal(row, sum(c*rows[k] for k, c in coefficients.items()))
        max_error = max(max_error, sum(abs(c) for c in coefficients.values()))
    assert sum(abs(c) for c in weights_for((-1, 3, 1), selected, max(work_bins)).values()) == 7
    # A joint work/heat contribution invisible on every training contrast.
    def interaction(w, h):
        return int((w,h) == (9,1))
    cross = {}
    for sign,w,h in rows:
        initial = h if sign == 1 else h+3
        cross[sign,w,h] = interaction(w, initial) - interaction(w+1-3*sign, initial+3*sign)
    assert all(cross[k]==0 for k in anchor) and cross[1,9,1]==1
    # Additivity still admits an alternating offset in work and one arbitrary offset per pair.
    def pair_label(h):
        return (h//6)*3+h%3 if h < source.ACTIVE else 15+h-source.ACTIVE
    component_count = len({pair_label(i) for i in range(source.TOP+1)})
    gauge = np.array([7+2*m for m in range(2)]
                     + [2*w+7*(w%2) for w in range(columns[1])]
                     + [2*h+pair_label(h)**2 for h in range(columns[2])])
    assert all(row @ gauge == 0 for row in rows.values())
    factors = {}
    for x in CFG["test_locations_in_L"]:
        km, kw, kh = (Fraction(1,(z-x)**2) for z in CFG["rotor_work_heat_in_L"])
        factors[str(x)] = [str(km+2*kw-3*kh), str(km-4*kw+3*kh)]
    scale = CFG["illustrative_G_SI"]*CFG["h_SI"]*CFG["one_cell_frequency_hz"]
    scale /= (CFG["c_SI"]*CFG["illustrative_distance_m"])**2
    work_supply = source.gibbs(source.THERM["work_top"], Fraction(*source.THERM["gibbs_ratio_work"]))
    heat_supply = source.gibbs(source.TOP, source.RATIO)
    def probability(key):
        sign, w, h = key
        initial = h if sign == 1 else h+3
        return Fraction(1, 6)*work_supply[w+9]*heat_supply[0]*heat_supply[initial]
    least = min(rows, key=probability)
    least_calibration = min(anchor, key=probability)
    return {"eligible_work_inputs": list(stocks), "low_heat_bins": pairs, "dormant": list(range(source.ACTIVE, source.TOP+1)),
            "distinct_table_entries": width, "contrasts": len(rows), "independent_contrasts": len(anchor),
            "predicted_contrasts": len(rows)-len(anchor), "additive_nullity_on_involved_tables": width-len(anchor),
            "thermal_components_including_dormant": component_count, "largest_interpolation_error_multiplier": max_error,
            "contrast_multiplier_from_a_known_root_pair_without_final_heat_receipt": float(f"{1/sin(source.ANGLE)**2:.10g}"),
            "mixed_term_changes_challenge_by": cross[1,9,1], "conditional_near_accelerations_in_common_units": factors,
            "illustrative_acceleration_unit_m_per_s2": float(f"{scale:.10g}"),
            "least_supplied_calibration_sign_w_h": list(least_calibration), "least_supplied_calibration_input_per_unfiltered_root": float(f"{float(probability(least_calibration)):.9g}"),
            "least_supplied_full_test_sign_w_h": list(least), "least_supplied_full_input_per_unfiltered_root": float(f"{float(probability(least)):.9g}"),
            "eligible_source_fraction_in_old_window": json.loads((HERE / CFG["eligible_stock"]).read_bytes())["all_energy_shells_and_no_loan_source"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = solve()
    encoded = (json.dumps(result, indent=2)+"\n").encode()
    target = HERE / "results.json"
    if parser.parse_args().check:
        if json.loads(target.read_bytes()) != result:
            raise ValueError("2238 result mismatch")
    else:
        target.write_bytes(encoded)
    print("2238 verified", hashlib.sha256(encoded).hexdigest()[:12])
