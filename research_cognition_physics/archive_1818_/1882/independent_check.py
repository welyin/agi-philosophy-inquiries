"""Prepare the two local thermal roles from the same paid inventory and retain its energy."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def text_table(table):
    return {f"cold_{c}_hot_{h}": str(value) for (c,h), value in sorted(table.items())}


def calculate():
    stock = json.loads((HERE.parent / "1876/results.json").read_bytes())["known_stock"]
    n, k = stock["N"], stock["K"]
    assert (n,k) == (128,63)
    landmarks = (0, 1, 2)
    cold, hot, blank = 3, 4, landmarks[0]
    raw = Counter()
    for normal in range(1, n):
        for hole in range(n):
            def occupied(site):
                return int(site != hole and (normal & (site ^ hole)).bit_count() % 2 == 0)
            if any(occupied(site) for site in landmarks):
                continue
            raw[occupied(cold), occupied(hot)] += 1
    ready = sum(raw.values())
    p_cold = Fraction(sum(raw[(1, h)] for h in (0, 1)), ready)
    p_hot = Fraction(k, n)
    unadjusted = {key: Fraction(count, ready) for key, count in raw.items()}
    calibrated = Counter()
    physical_moves = 0
    for (c,h), count in raw.items():
        cond = Fraction(raw[c,1], raw[c,0]+raw[c,1])
        assert cond == Fraction(k-c, n-4)
        for key in range(64):
            # The blank is an already paid KG cell in its lower state, not a new reservoir.
            h_final, blank_final = (h,0) if key < 62+c else (0,h)
            assert h_final + blank_final == h
            calibrated[c,h_final] += count
            physical_moves += count * int(blank_final == 1)
    calibrated = {key: Fraction(count, ready*64) for key,count in calibrated.items()}
    for (c,h), prob in calibrated.items():
        assert prob == (p_cold if c else 1-p_cold)*(p_hot if h else 1-p_hot)
    corrections = [p_hot/Fraction(k-c,n-4) for c in (0,1)]
    assert corrections == [Fraction(31,32), Fraction(63,64)]
    ratio = calibrated[0,1]/calibrated[1,0]
    move_rate = Fraction(physical_moves, ready*64)
    assert unadjusted[0,1]+unadjusted[1,1]-p_hot == move_rate
    return {
        "stock_slots_paid_gaps": [n,k],
        "number_of_accepted_normal_hole_pairs": ready,
        "readiness_given_the_original_qualified_stock": str(Fraction(ready,n*(n-1))),
        "screen_sites_cold_hot_blank": [list(landmarks),cold,hot,blank],
        "cold_high_probability": str(p_cold),
        "target_hot_high_probability": str(p_hot),
        "single_stock_before_routing": text_table(unadjusted),
        "hot_retention_conditioned_on_cold_low_then_high": [str(x) for x in corrections],
        "min_fixed_fresh_fair_bits_in_diagonal_keep_or_swap_class": 6,
        "mean_energy_quanta_moved_from_hot_to_blank_per_ready_preparation": str(move_rate),
        "exact_product_from_same_inventory": text_table(calibrated),
        "full_exchange_positive_to_negative_rate_before": str(unadjusted[0,1]/unadjusted[1,0]),
        "full_exchange_positive_to_negative_rate_after": str(ratio),
        "log_exchange_asymmetry_nats_after": round(math.log(float(ratio)),12),
        "unit_exchange_mean_positive_minus_negative_quanta": str(calibrated[0,1]-calibrated[1,0]),
        "stock_microstates_for_which_blank_is_initially_upper": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    path = HERE / "independent_results.json"
    if args.check:
        if result != json.loads(path.read_bytes()):
            raise SystemExit("Registered source and replay differ")
        signature = hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()
        print("1882 independent verified", signature[:12])
    else:
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
