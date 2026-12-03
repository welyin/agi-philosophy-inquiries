"""Pairwise-uniform physical routes for the three-station forward/reverse test."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path


SIZES = (32, 1, 1, 8, 8)
PARENT = 129
ADDRESSES = PARENT * sum(SIZES)**2
WIRES = ((1, 4), (2, 3), (3, 2), (4, 1))
# Conditional on the distinguished parent address, integer weights out of 2500.
# Order in both arms: empty, 5+, 5-, 2+, 2-.
TABLES = {
    "equal_first_three_absolute_rates_low_ratio": (
        (1024, 50, 42, 392, 92), (42, 0, 0, 0, 8), (42, 0, 0, 8, 0),
        (392, 0, 8, 0, 0), (100, 0, 0, 0, 300)),
    "equal_first_three_absolute_rates_high_ratio": (
        (1024, 0, 42, 392, 142), (42, 0, 0, 0, 8), (42, 0, 0, 8, 0),
        (392, 0, 8, 0, 0), (100, 50, 0, 0, 250)),
    "balanced_first_three_only_high_ratio": (
        (1032, 0, 50, 400, 118), (50, 0, 0, 0, 0), (50, 0, 0, 0, 0),
        (400, 0, 0, 0, 0), (68, 50, 0, 0, 282)),
    "balanced_first_three_only_low_ratio": (
        (982, 50, 0, 350, 218), (0, 0, 0, 0, 50), (0, 0, 0, 50, 0),
        (350, 0, 50, 0, 0), (268, 0, 0, 0, 132))}


def shown(x):
    return round(float(x), 12) + 0.0


def test_router(table):
    arm_size = sum(SIZES)
    groups = [i for i, size in enumerate(SIZES) for _ in range(size)]
    high, low = [], []
    for i in groups:
        hrow = [F(table[i][j], arm_size**2 * SIZES[i] * SIZES[j]) for j in groups]
        lrow = [(F(PARENT, arm_size**2) - x) / (PARENT - 1) for x in hrow]
        assert sum(hrow) == sum(lrow) == F(1, arm_size) and min(lrow) >= 0
        assert all((a + (PARENT - 1) * b) / PARENT == F(1, arm_size**2)
                   for a, b in zip(hrow, lrow))
        high.append(hrow)
        low.append(lrow)
    for conditional in (high, low):
        assert all(sum(col) == F(1, arm_size) for col in zip(*conditional))

    def mass(kernel, first, second):
        return sum(kernel[a][b] for a, i in enumerate(groups) if i == first
                   for b, j in enumerate(groups) if j == second)

    forward = mass(high, 0, 0) / PARENT
    backwards = [mass(low, i, j) * F(PARENT - 1, PARENT) for i, j in WIRES]
    assert all(x == forward for x in backwards[:3])
    return {"all_pair_address_marginals_exactly_uniform": True,
            "forward_numerator_over_322500": int(forward * ADDRESSES),
            "reverse_numerators_over_322500": [int(x * ADDRESSES) for x in backwards],
            "fourth_odds": str(forward / backwards[3]),
            "fourth_log_odds": shown(math.log(forward / backwards[3]))}


def runs_for_two_simple_hypotheses(p0, p1):
    # Equal-prior minimum error <= (sum sqrt(pq))**n / 2.
    rho = math.sqrt(p0 * p1) + math.sqrt((1-p0) * (1-p1))
    return math.ceil(math.log(.1) / math.log(rho))


def run():
    declared = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8-sig"))
    assert declared["parent_ground_excited"] == [128, 1]
    assert all(declared[key] == list(SIZES) for key in
               ("child_A_empty_highplus_highminus_lowplus_lowminus",
                "child_B_empty_highplus_highminus_lowplus_lowminus"))
    assert declared["routes_A_and_B_local_indices"] == [list(w) for w in WIRES]
    transition = F(str(declared["calibrated_equal_transition_probability"]))
    route_weight = F(str(declared["route_choice_probability"]))
    cases = {name: test_router(table) for name, table in TABLES.items()}
    assert [v["fourth_odds"] for v in cases.values()] == [
        "128/129", "512/491", "516/491", "491/516"]
    normal = F(1024, ADDRESSES)
    alternative = F(982, ADDRESSES)
    assert normal == F(1, 129) * F(32, 50)**2 == F(128, 129)*F(1, 50)*F(8, 50)
    # In the one-site-subset identity, swapping a chosen and an unchosen address
    # leaves exactly their two basis vectors with opposite signs.
    empty_indices = set(range(32))
    swapped = (empty_indices - {0}) | {49}
    assert [int(i in empty_indices) - int(i in swapped) for i in range(50)] == [1]+[0]*48+[-1]
    return {
        "example_populations_P_A_B": [[128, 1], list(SIZES), list(SIZES)],
        "conditional_high_parent_route_tables_integer_units_1_over_2500": TABLES,
        "full_opportunity_probabilities_with_unit_conversion": cases,
        "independent_baseline_each_direction": shown(normal),
        "largest_absolute_change_with_three_absolute_calibrations": shown(normal-alternative),
        "two_absolute_rate_errors_each_below_to_resolve": shown((normal-alternative)/2),
        "actual_proposed_menu_fourth_reverse_per_all_ready_opportunities": {
            "gate_probability": shown(transition), "route_probability": shown(route_weight),
            "uniform_or_strongest_hidden_route": [
                shown(v*transition*route_weight) for v in (normal, alternative)],
            "equal_prior_error_0_05_sufficient_repetitions_binary_fourth_reverse_only":
                runs_for_two_simple_hypotheses(normal*transition*route_weight,
                                               alternative*transition*route_weight)},
        "ideal_discrimination": {"scope": "independent fresh complete preparations, known unit gate, two simple binary reverse rates",
                                 "opportunities_sufficient_for_equal_prior_error_0_05":
                                     runs_for_two_simple_hypotheses(normal, alternative)},
        "all_material_placements_uniform_classical_address_requirement": {
            "support_size": ADDRESSES, "entropy_bits": shown(math.log2(ADDRESSES)),
            "max_exact_acceptance_at_fixed_fair_bit_budget": {
                str(m): shown(F((2**m // ADDRESSES) * ADDRESSES, 2**m)) for m in (18, 19, 20, 24)}},
        "after_observing_high_unique_parent_without_replacement": {
            "next_high_given_first_high": 0, "second_high_marginal": shown(F(1,129))}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    output = (json.dumps(run(), indent=2) + "\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if cli.parse_args().check:
        if json.loads(path.read_bytes()) != json.loads(output):
            raise SystemExit("2255 independent replay mismatch")
    else:
        path.write_bytes(output)
    print("2255 pairwise address tests", hashlib.sha256(output).hexdigest()[:12])
