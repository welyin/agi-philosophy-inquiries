"""Two-site relay, finite thermal ladder, and an independently metered side store."""
import argparse
from fractions import Fraction as F
import hashlib
from itertools import product
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def high_contact(a, b, j, k, gap, side, top, side_top):
    if a == b:
        return a, b, j, k
    sign = a-b
    target_j = j-sign*(gap+side)
    target_k = k+sign*side
    if 0 <= target_j <= top and 0 <= target_k <= side_top:
        return b, a, target_j, target_k
    return a, b, j, k


def route(state, gap, side, cfg):
    low, first, last, high, j, k = state
    low, first = first, low
    first, last = last, first
    last, high, j, k = high_contact(last, high, j, k, gap, side,
                                    cfg["battery_top"], cfg["side_store_top"])
    first, last = last, first
    low, first = first, low
    return low, first, last, high, j, k


def test_route(gap, side, cfg):
    size = 0
    for signs in product(range(2), repeat=4):
        for j, k in product(range(cfg["battery_top"]+1), range(cfg["side_store_top"]+1)):
            state = (*signs, j, k)
            out = route(state, gap, side, cfg)
            assert route(out, gap, side, cfg) == state
            assert sum(out[:4]) == sum(signs) and out[1:3] == state[1:3]
            # The common baseline and the common level spacing multiply invariants.
            assert gap*out[3]+sum(out[-2:]) == gap*state[3]+j+k
            size += 1
    return size


def current(ratio, odds_low, odds_high, gap, side, cfg):
    up = down = 0
    ladder = [ratio**j for j in range(cfg["battery_top"]+1)]
    for low, high in product(range(2), repeat=2):
        source = odds_low**low/(1+odds_low) * odds_high**high/(1+odds_high)
        for j, p in enumerate(ladder):
            out = route((low, 0, 0, high, j, cfg["side_store_start"]), gap, side, cfg)
            weight = source*p/sum(ladder)
            if out[3] > high:
                up += weight
            if out[3] < high:
                down += weight
    assert up > 0 and down > 0
    np.testing.assert_allclose(float(up/down), float(odds_low/odds_high*ratio**(gap+side)),
                               rtol=3e-14, atol=1e-15)
    return up, down


def returned(value):
    return str(value) if isinstance(value, F) else float(format(value, ".12g"))


def measure(ratio, cfg, gap_low, charge_low):
    gaps = [1, cfg["new_split_charge_work_in_battery_cells"]]
    gaps.append(sum(gaps))
    low_odds = [gap_low, charge_low, gap_low*charge_low]
    high_odds = [v*ratio**d for v, d in zip(low_odds, gaps)]
    assert math.isclose(float(high_odds[2]), float(high_odds[0]*high_odds[1]))
    record = {}
    for i, name in enumerate(("A", "B", "C", "C_extra_store")):
        role = min(i, 2)
        side = int(i == 3)
        up, down = current(ratio, low_odds[role], high_odds[role], gaps[role], side, cfg)
        if not side:
            assert math.isclose(float(up), float(down), rel_tol=2e-14)
        record[name] = {key: returned(x) for key, x in (
            ("upper_site_plus", high_odds[role]/(1+high_odds[role])),
            ("forward", up), ("reverse", down), ("forward_over_reverse", up/down),
            ("signed_current", up-down), ("mean_side_gain_in_cells", side*(up-down)))}
    return record


def calculate(cfg):
    static = json.loads((HERE/cfg["static_calibration"]).read_bytes())["static"]
    old = json.loads((HERE/cfg["signed_tree_roles"]).read_bytes())
    assert old["children"][0] == [1, 1] and old["children"][1] == [3, 2]
    assert old["clock"] == [0, 1, 0, 1] and old["charge"] == [0, 0, 1, 1]
    thermal = json.loads((HERE/cfg["thermal_contact"]).read_bytes())
    assert cfg["relay_count"] == 2
    K = static["K"]
    np.testing.assert_allclose(K, static["local_lapses_at_a_b"][1]/static["local_lapses_at_a_b"][0],
                               rtol=8e-12)
    low, charge = F(cfg["low_neutral_odds"]), F(cfg["low_charged_odds"])
    p_low = F(thermal["fresh_product"]["excited_fraction_at_balance"])
    assert low*charge == p_low/(1-p_low)
    assert [low/(1+low), charge/(1+charge)] == list(map(F, thermal["fixed_single_marginals"]))
    r = math.exp(math.log(float(low))*(K-1))
    size = {str((d, s)): test_route(d, s, cfg) for d, s in ((1, 0), (2, 0), (2, 1))}
    rational = measure(F(1, 3), cfg, low, charge)
    assert rational["C"]["upper_site_plus"] == "1/55"
    return {"static_clock_ratio": K, "new_thermal_ladder_ratio": returned(r),
            "checked_full_basis_columns_by_gap_and_side": size,
            "static_endpoint_example": measure(r, cfg, float(low), float(charge)),
            "separate_exact_K2_fixture": rational}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(json.loads((HERE/"inputs.json").read_bytes()))
    data = (json.dumps(result, indent=2)+"\n").encode()
    path = HERE/"results.json"
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("Clock-charge relay results changed")
    else:
        path.write_bytes(data)
    print("2007", hashlib.sha256(data).hexdigest()[:12])
