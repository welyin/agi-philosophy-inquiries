"""First-plateau SINIS routes and a charge-to-calorimeter holdout."""
import argparse
import hashlib
import json
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path


def show(x):
    return round(float(x), 11) + 0.0


def observations(route):
    entry, exit_lead = route
    charge = int(entry == "L") - int(exit_lead == "L")
    left = route.count("L")
    right = 2 - left
    return charge, left, right


def law(j, d, split):
    return {"LL": (1 - split + d) / 2, "RR": (1 - split - d) / 2,
            "LR": (split + j) / 2, "RL": (split - j) / 2}


def moments(weights):
    assert sum(weights.values()) == 1 and min(weights.values()) >= 0
    jc = jd = c2 = d2 = cd = F(0)
    for route, weight in weights.items():
        charge, left, right = observations(route)
        difference = F(left - right, 2)
        assert charge**2 + difference**2 == 1 and charge * difference == 0
        jc += weight * charge
        jd += weight * difference
        c2 += weight * charge**2
        d2 += weight * difference**2
        cd += weight * charge * difference
    return jc, jd, c2, d2, cd


def twice(d, split_kind):
    same = "LL" if d >= 0 else "RR"
    first, second = ("LR", "RL") if split_kind else ("LL", "RR")
    blocks = {(same, same): abs(d), (first, second): (1 - abs(d)) / 2,
              (second, first): (1 - abs(d)) / 2}
    totals = defaultdict(F)
    split = F(0)
    for pair, probability in blocks.items():
        obs = [observations(route) for route in pair]
        totals[tuple(map(sum, zip(*obs)))] += probability
        split += probability * F(sum(abs(row[0]) for row in obs), 2)
    return dict(totals), split


def finite_energy(weights, relative_width):
    ratio = relative_width / (2 + relative_width)
    # Each event has a calibrated positive deposit in units of the lower edge.
    # The extrema of a two-arm normalized difference occur at the corners.
    maxima = []
    for first, second in product((1, 1 + relative_width), repeat=2):
        residual = F(0)
        for route, weight in weights.items():
            charge, _, _ = observations(route)
            left = sum(heat for lead, heat in zip(route, (first, second)) if lead == "L")
            heat_difference = F(2 * left, first + second) - 1
            residual += weight * (charge**2 + heat_difference**2 - 1)
        maxima.append(residual)
    split = sum(w for route, w in weights.items() if route[0] != route[1])
    assert min(maxima) == 0 and max(maxima) == split * ratio**2
    return min(maxima), max(maxima)


def run():
    resistance_ratio = F(65, 100)
    d = (1 - resistance_ratio) / (1 + resistance_ratio)
    j = F(0)
    low, high = abs(j), 1 - abs(d)
    independent = (1 - d*d + j*j) / 2
    cases = {}
    for name, f in (("same_lead_only", low), ("memoryless", independent),
                    ("maximal_split", high)):
        routes = law(j, d, f)
        jc, jd, c2, d2, cd = moments(routes)
        assert (jc, jd, c2, d2, cd) == (j, d, f, 1 - f, 0)
        energy = finite_energy(routes, F(1, 5))
        cases[name] = {"route_probabilities": {k: show(v) for k, v in routes.items()},
                       "split_probability": show(f), "mean_D_squared": show(d2),
                       "charge_variance": show(c2 - j*j), "D_variance": show(d2 - d*d),
                       "second_moment_residual_for_20pct_band": list(map(show, energy))}
    block_a, f_a = twice(d, False)
    block_b, f_b = twice(d, True)
    assert block_a == block_b and (f_a, f_b) == (low, high)

    # Check signs, sharpness and feasibility away from the zero-bias example.
    for i in range(-8, 9):
        for k in range(-8 + abs(i), 9 - abs(i)):
            test_j, test_d = F(i, 8), F(k, 8)
            for f in (abs(test_j), 1 - abs(test_d),
                      (1 - test_d**2 + test_j**2) / 2):
                assert moments(law(test_j, test_d, f))[:3] == (test_j, test_d, f)
    return {
        "published_DC_model_gap_microeV": 208, "published_DC_model_RL_over_RR": show(resistance_ratio),
        "published_S2_SigmaV_interval_pW_per_K5": [100, 126],
        "ideal_two_jump_zero_bias_example": {
            "fraction_mean_left": show((1 + d) / 2), "mean_D": show(d),
            "two_variances_sum": show(1 - j*j - d*d), "models": cases},
        "identical_two_cycle_totals_Q_NL_NR": {str(k): show(v) for k, v in sorted(block_a.items())},
        "two_cycle_hidden_split_fractions": list(map(show, (f_a, f_b))),
        "finite_energy_20pct_band_max_squared_contrast_in_split_event": show(F(1, 121)),
        "sample_scope": "Printed fit inputs; conditional predictions, not measured event fractions."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    output = (json.dumps(run(), indent=2) + "\n").encode()
    target = Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        if json.loads(target.read_bytes()) != json.loads(output):
            raise SystemExit("2252 independent replay mismatch")
    else:
        target.write_bytes(output)
    print("2252 independent two-trap holdout", hashlib.sha256(output).hexdigest()[:12])
