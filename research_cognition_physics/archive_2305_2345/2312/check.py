"""Exact population consistency on the two ancestral receiver ladders."""
import argparse
from collections import deque
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_bytes())


def solve(low, high, steps):
    """Propagate microstate population ratios, checking every other edge."""
    weights = {low: Fraction(1)}
    queue = deque([low])
    conflicts = []
    while queue:
        k = queue.popleft()
        for gap, ratio in steps.items():
            for sign in (-1, 1):
                other = k + sign * gap
                if not low <= other <= high:
                    continue
                target = weights[k] * ratio ** sign
                if other not in weights:
                    weights[other] = target
                    queue.append(other)
                elif weights[other] != target:
                    conflicts.append((k, other))
    assert len(weights) == high - low + 1
    return weights, conflicts


def calculate():
    inputs = read("inputs.json")
    matter, heat, old = map(read, inputs["source_archive"])
    narrow_low, narrow_high = inputs["narrow_window"]
    low, high = inputs["window"]
    z = Fraction(*inputs["test_reference_ratio"])
    factor = Fraction(*inputs["narrow_eight_factor"])
    three = heat["gap_steps"]
    levels = matter["matter_levels"]
    eight = levels["B_parent"] - levels["B_daughter"]
    assert (three, eight) == (3, 8) and matter["radiation_top"] >= high
    assert Fraction(*matter["gibbs_ratio_radiation"]) == z
    assert old["optional_old_two_mode_comparator"]["initial_W_R_H"] == [2, high, 0]
    # Positive states with identical weights inside each receiver energy shell.
    steps = {three: z**three, eight: z**eight}
    exact, conflicts = solve(low, high, steps)
    assert not conflicts and all(exact[k] == z**(k-low) for k in exact)
    altered = dict(steps)
    altered[eight] *= factor
    narrow, conflicts = solve(narrow_low, narrow_high, altered)
    assert not conflicts and all(narrow[k+1] < narrow[k] for k in range(low, narrow_high))
    assert solve(low, high, altered)[1]
    by_three = narrow[high-three] * altered[three]
    by_eight = narrow[high-eight] * altered[eight]
    assert by_eight / by_three in (factor**3, factor**-3)
    cycle = [low]
    for _ in range(11):
        k = cycle[-1]
        cycle.append(k + (three if k + three <= high else -eight))
    assert cycle[0] == cycle[-1] and len(set(cycle)) == 11
    normalizer = sum((k+1)*exact[k] for k in exact)
    marginal = {k: (k+1)*exact[k]/normalizer for k in sorted(exact)}
    assert sum(marginal.values()) == 1
    e3, e8 = inputs["uniform_log_tolerances"]
    return {
        "population_unit": "one occupation microstate; K+1 states per shell",
        "test_window": [low, high],
        "cycle": cycle,
        "raw_shell_odds_4_to_7": str(marginal[7]/marginal[4]),
        "corrected_odds_4_to_7": str(exact[7]/exact[4]),
        "positive_decreasing_narrow_counterexample": {
            "weights_relative_to_low": [str(narrow[k]) for k in sorted(narrow)],
            "three_gap_ratio": str(altered[three]),
            "eight_gap_ratio": str(altered[eight]),
            "two_predictions_for_last_weight": [str(by_three), str(by_eight)],
            "prediction_eight_over_three": str(by_eight / by_three),
        },
        "allowable_log_cycle_discrepancy": round(8*e3 + 3*e8, 10),
        "max_inverse_temperature_difference_times_Delta": round(e3/3 + e8/8, 12),
        "tested_equilibrium_predicate_for_selected_R14_H0": {
            "given_shell_initial_R14_probability": 1,
            "shell_uniform_R14_probability": str(Fraction(1, high+1)),
            "shell_total_variation": str(Fraction(high, high+1)),
        },
        "measured_in_apparatus": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2, allow_nan=False) + "\n").encode()
    dest = HERE / "results.json"
    if args.check:
        if dest.read_bytes() != data:
            raise SystemExit("2312 result mismatch")
    else:
        with dest.open("xb") as handle:
            handle.write(data)
    print("2312", sha256(data).hexdigest()[:12])
