"""Check the electric-basis plaquette witness with exact rational spectral bounds."""
import argparse
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path


OUT = Path(__file__).with_name("independent_results.json")
DIRECTIONS = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1))
# DOI 10.5281/zenodo.14652433, the electric column and *downward*
# Monte Carlo error of plaquette_data_ququint_pbc.csv.
READINGS = [
    ("0.01", "0.0623769404579481", "0.0446435891360388"),
    ("1", "0.3667961254524445", "0.0496797058903088"),
    ("sqrt(10)", "0.7240577885054638", "0.0397221249317448"),
    ("10", "0.7128258064227673", "0.0368295181377306"),
    ("100", "0.7432378051375638", "0.0396162272606324"),
]


def electric_basis(ell):
    states = list(itertools.product(range(-ell, ell + 1), repeat=3))
    index = {state: k for k, state in enumerate(states)}
    neighbors = []
    for state in states:
        linked = []
        for direction in DIRECTIONS:
            for sign in (-1, 1):
                dst = tuple(x + sign * dx for x, dx in zip(state, direction))
                if dst in index:
                    linked.append(index[dst])
        neighbors.append(linked)
    inside = [max(map(abs, state)) <= 1 for state in states]
    return neighbors, inside


def eigen_bracket(graph, penalty):
    # 8 B + k P + I is nonnegative. Its row ratios on any strictly
    # positive vector bracket the largest eigenvalue. All numbers are exact.
    neighbors, inside = graph
    x = [1] * len(inside)
    diagonal = [1 + penalty * int(flag) for flag in inside]
    for _ in range(250):
        y = [a * d + sum(x[j] for j in adjacent)
             for a, d, adjacent in zip(x, diagonal, neighbors)]
        x, old_x = y, x
    ratios = [Fraction(a, b) for a, b in zip(x, old_x)]
    return [(r - 1 - penalty) / 8 for r in (min(ratios), max(ratios))]


def calculate():
    central = electric_basis(1)
    full = electric_basis(2)
    central_bound = eigen_bracket(central, 0)
    full_bound = eigen_bracket(full, 0)
    assert central_bound[1] - central_bound[0] < Fraction(1, 10**12)
    penalized = {k: eigen_bracket(full, k)[1] for k in range(1, 33)}
    result = {
        "three_rotor_central_27_max": [float(v) for v in central_bound],
        "five_level_125_max": [float(v) for v in full_bound],
        "conditional_results": {},
        "measured_one_rotor_outer_prob_strong_intermediate_weak": [.01, .005, .08],
        "source": "https://doi.org/10.5281/zenodo.14652433",
    }
    for label, read, err in READINGS:
        central_value, sigma = Fraction(read), Fraction(err)
        entries = []
        for w in (0, 1, 2, 3):
            beta_low = central_value - w * sigma
            weight, best_k = max([((beta_low - bound) * 8 / k, k)
                                  for k, bound in penalized.items()])
            margin = beta_low - central_bound[1]
            gentle = (max(margin, 0) / (2 * full_bound[1])) ** 2
            entries.append({
                "reported_downward_widths": w,
                "central_sector_exclusion_margin": float(margin),
                "probability_outside_27_lower": float(max(weight, gentle)),
                "projection_trace_distance_bound_on_probability": float(gentle),
                "dual_penalty_over_eight": best_k,
            })
        result["conditional_results"][label] = entries
    for label in ("sqrt(10)", "10", "100"):
        assert result["conditional_results"][label][2]["probability_outside_27_lower"] > 0
    # Independent charge-conjugation test. The recorded electric histogram
    # at x=100 has these least-denominator weights. Statistical statements
    # require ordinary IID repetitions and a calibrated sign readout.
    counts = [10, 39, 163, 74, 14]
    positive, negative = sum(counts[3:]), sum(counts[:2])
    n = positive + negative
    imbalance = positive / n
    divergence = (imbalance * math.log(2 * imbalance)
                  + (1 - imbalance) * math.log(2 * (1 - imbalance)))
    tail = Fraction(2 * sum(math.comb(n, k) for k in range(positive, n + 1)), 2**n)
    result["charge_conjugation_check_x100"] = {
        "minimal_integer_counts_minus2_to_plus2": counts,
        "conditional_nonzero_counts_plus_minus": [positive, negative],
        "two_sided_binomial_p_if_300_iid": float(tail),
        "two_sided_chernoff_upper_any_integer_multiple_iid":
            round(2 * math.exp(-n * divergence), 12),
        "reported_sign_expectation": (positive - negative) / sum(counts),
        "total_variation_to_any_sign_symmetric_reported_law":
            (abs(counts[0] - counts[4]) + abs(counts[1] - counts[3])) / (2 * sum(counts)),
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.write:
        OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    elif result != json.loads(OUT.read_text(encoding="utf-8")):
        raise SystemExit("3016 independent result mismatch")
    print("3016 independent rational plaquette bounds and source values verified")
