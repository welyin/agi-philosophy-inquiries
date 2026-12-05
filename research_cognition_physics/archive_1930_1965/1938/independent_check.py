"""Finite activation of the two registered sources in one static clock's units."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path


HERE = Path(__file__).resolve().parent


def archived(round_number, filename):
    return json.loads((next(HERE.parent.parent.glob("archive_*/" + str(round_number))) / filename).read_text(encoding="utf-8"))


def inversions(na, nb, pa, pb, gap_ratio):
    # Each occupation pattern is an eigenstate. Multiplicity is irrelevant to
    # existence of an inversion, but enters the exhaustive microscopic check.
    levels = sorted(
        (i + j * gap_ratio,
         pa**i * (1 - pa)**(na - i) * pb**j * (1 - pb)**(nb - j), i, j)
        for i in range(na + 1) for j in range(nb + 1)
    )
    return [((i, j), (k, l)) for row, (e, p, i, j) in enumerate(levels)
            for f, q, k, l in levels[row + 1:] if e < f and p < q]


def battery_readout(plus, minus, step):
    return {"plus": float(plus), "minus": float(minus), "zero": float(1 - plus - minus),
            "signed_mean_in_inner_gap": float((plus - minus) * step)}


def error_radius(pa, pb):
    def gap_log(p):
        return math.log((1 - p) / p)

    def interval(width):
        return (gap_log(pb + width) / gap_log(pa - width),
                gap_log(pb - width) / gap_log(pa + width))

    low, high = 0.0, 0.001
    for _ in range(55):
        mid = (low + high) / 2
        lower, upper = interval(mid)
        if 7 / 6 < lower and upper < 6 / 5:
            low = mid
        else:
            high = mid
    return low, interval(0.00008)


def restore_test(x, y, gap_ratio, step):
    def swap(word, battery):
        return {(x, 1): (y, 2), (y, 2): (x, 1),
                (y, 1): (x, 0), (x, 0): (y, 1)}.get((word, battery), (word, battery))

    def energy(word, battery):
        return (word & 127).bit_count() + (word >> 7).bit_count() * gap_ratio + battery * step

    for word in range(8192):
        for battery in range(3):
            end = swap(word, battery)
            assert swap(*end) == (word, battery)
            assert energy(*end) == energy(word, battery)
    # Non-product input, including coherent components crossing the two outcomes.
    vector = {(x, 1, 0): 1+2j, (y, 1, 1): -3j, (x, 1, 1): -1, (42, 1, 0): 5j}
    def apply(vector):
        return {(*swap(word, battery), partner): c for (word, battery, partner), c in vector.items()}
    assert apply(apply(vector)) == vector
    return {"basis_states": 8192 * 3, "involutive": True, "conserves_exact_energy": True,
            "partner_superposition_restored_including_phase": True}


def calculate():
    source = archived(1935, "inputs.json")
    static = archived(1865, "results.json")["static"]
    pa = Fraction(source["probability_excited_A"]).limit_denominator(100)
    pb = Fraction(source["probability_excited_B"]).limit_denominator(100)
    r = Fraction(str(static["K"]))
    assert (pa, pb) == (Fraction(2, 7), Fraction(1, 4)) and source["delta"] == 1
    per_size = {}
    for n in range(1, 14):
        active = {}
        for na in range(n + 1):
            found = inversions(na, n - na, pa, pb, r)
            if found:
                active[f"{na}A+{n-na}B"] = found
        per_size[str(n)] = active
    assert all(not per_size[str(n)] for n in range(1, 13))
    assert per_size["13"] == {"7A+6B": [((0, 6), (7, 0))]}

    plus = pa**7 * (1 - pb)**6
    minus = (1 - pa)**7 * pb**6
    step = 7 - 6 * r
    x, y = 127, 63 << 7
    levels, weights = [], []
    for word in range(8192):
        i, j = (word & 127).bit_count(), (word >> 7).bit_count()
        levels.append(i + j * r)
        weights.append(pa**i * (1-pa)**(7-i) * pb**j * (1-pb)**(6-j))
    assert sum(weights) == 1
    initial_energy = sum(p * e for p, e in zip(weights, levels))
    passive_energy = sum(p * e for p, e in zip(sorted(weights, reverse=True), sorted(levels)))
    assert initial_energy - passive_energy == (plus - minus) * step
    # Exponential one-sided error bound for i.i.d. +1,-1,0 observations.
    affinity_loss = (math.sqrt(plus) - math.sqrt(minus))**2
    count = math.ceil(math.log(0.05) / math.log1p(-affinity_loss))
    radius, sigma_bounds = error_radius(float(pa), float(pb))
    correlated_plus = pa**7 * (1 - pb)
    correlated_minus = (1 - pa)**7 * pb
    return {"round": 1938, "p_A": str(pa), "p_B": str(pb), "outer_gap_over_inner": str(r),
            "odds_log_ratio_sigma": math.log(3) / math.log(2.5),
            "common_temperature_outer_excited_if_inner_fixed": 1 / (1 + 2.5**float(r)),
            "activation_patterns_by_total_size": per_size, "gap_7_minus_6r": float(step),
            "independent_sources_battery": battery_readout(plus, minus, step),
            "exact_probabilities": [str(plus), str(minus)], "positive_negative_odds": str(plus / minus),
            "largest_cyclic_unitary_mean_decrease_inner_gap": float(initial_energy - passive_energy),
            "inner_gap_KG_if_using_1865_hardware": static["one_grid_energy_KG"],
            "mean_decrease_KG_if_using_1865_hardware": float((plus-minus)*step) * static["one_grid_energy_KG"],
            "iid_batches_sufficient_for_95pct_correct_positive_sign": count,
            "maximum_absolute_calorimeter_error_per_signed_probability_for_sign": float((plus-minus) / 2),
            "uniform_radius_in_each_source_probability_supremum": radius,
            "sigma_interval_at_8e_minus5_occupancy_error": sigma_bounds,
            "same_individual_AB_law_B_reused_across_batch": battery_readout(correlated_plus, correlated_minus, step),
            "coherent_reversible_test": restore_test(x, y, r, step)}


def rounded(value):
    if isinstance(value, float):
        return float(f"{value:.12g}")
    if isinstance(value, (list, tuple)):
        return [rounded(item) for item in value]
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    data = (json.dumps(rounded(calculate()), indent=2, sort_keys=True) + "\n").encode()
    target = HERE / "independent_results.json"
    if parser.parse_args().check:
        if target.read_bytes() != data:
            raise SystemExit("archived finite-inventory calculation differs")
    else:
        target.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
