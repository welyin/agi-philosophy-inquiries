"""Exact synchronous-pump counterexample and replay of printed PTB current numbers."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path


HERE = Path(__file__).resolve().parent


def bits(s):
    return tuple(map(int, s))


def complement(row):
    return tuple(2 - n for n in row)


def pages(row):
    a, b, c = row
    return a - b, b - c


def block(part):
    half = [bits(x) for x in part.split()]
    return half + [complement(row) for row in half]


def histogram(rows, column):
    return [sum(row[column] == i for row in rows) for i in range(3)]


def test_inventory(rows):
    states = []
    for shift in range(len(rows)):
        islands = (4, 4)
        for row in rows[shift:] + rows[:shift]:
            # Either time order of incoming emission and outgoing capture
            # fits in the same physical charge range 0 through 8.
            assert islands[0] >= row[1] and islands[1] >= row[2]
            assert islands[0] + row[0] <= 8 and islands[1] + row[1] <= 8
            step = pages(row)
            islands = tuple(old + change for old, change in zip(islands, step))
            states.extend(islands)
        assert islands == (4, 4)
    return min(states), max(states)


def compute():
    # Counts are numbers of electrons transferred by the three real pumps.
    plus = block("221 111 100 010")
    minus = block("110 000 211 121")
    assert [pages(row) for row in plus] == [pages(row) for row in minus]
    first = [histogram(plus, j) for j in range(3)]
    second = [histogram(minus, j) for j in range(3)]
    assert first == second == [[2, 4, 2]] * 3
    assert all(sum(row[j] for row in rows) == 8 for rows in (plus, minus) for j in range(3))
    assert test_inventory(plus) == test_inventory(minus) == (2, 6)
    quiet = [[row[2] for row in rows if pages(row) == (0, 0)] for rows in (plus, minus)]
    assert quiet == [[1, 1], [0, 2]]
    assert sum(quiet[0]) == sum(quiet[1])
    alpha = F(1, 250)
    # Joint count and charge are per all synchronized slots in a stationary
    # ensemble, obtained exactly by random cyclic phase within rare blocks.
    quiet_total = 1 - alpha + alpha * F(len(quiet[0]), 8)
    joint_bad = [alpha * F(sum((n-1)**2 for n in data), 8) for data in quiet]
    marginal = [(1-alpha)*(n == 1) + alpha*F(first[0][n], 8) for n in range(3)]
    assert sum(marginal) == 1
    # At most two out of three P3 triggers are simultaneous in a complete
    # 531-pulse trace. A direct terminal validation was not used for this trace.
    charge_e = 1.602176634e-19
    pulses, inferred, duration, sigma_count = 531, 524, 17.7, .08
    eta, target, tail = .9, 1.5e-5, .05
    n95 = math.ceil(math.log(tail) / math.log1p(-eta * target))
    assert (1 - eta*target)**(n95-1) > tail >= (1-eta*target)**n95
    return {
        "paper_preprint_fig3E": {
            "p3_triggers": pulses, "inferred_mode_e": inferred,
            "model_probability_at_mode": .994, "sd_e": sigma_count,
            "duration_s": duration, "effective_trigger_rate_Hz": pulses/duration,
            "inferred_current_aA": round(inferred*charge_e/duration*1e18, 7),
            "inferred_current_sd_zA": round(sigma_count*charge_e/duration*1e21, 7),
            "nominal_missed_fraction": round((pulses-inferred)/pulses, 9),
            "uncertainty_ratio_to_p3_alone": 3.9/sigma_count,
            "simultaneous_slots_in_complete_sequence": pulses*2//3,
            "fig3A_leading_p0_p1_p2": [.9999,.0001,8e-10],
            "fig3B_leading_p0_p1_p2": [.4867,.5133,5e-6]},
        "model_witness_not_measured": {
            "eight_slots_A": plus, "eight_slots_B": minus,
            "all_named_island_changes": [pages(row) for row in plus],
            "per_pump_histograms_n012_within_block": first,
            "finite_island_charge_range_over_all_cyclic_offsets": test_inventory(plus),
            "total_source_and_drain_each_in_e": 8,
            "quiet_terminal_charge_A_then_B": quiet,
            "rare_block_probability": float(alpha),
            "single_pump_calibration_n012": [float(x) for x in marginal],
            "quiet_page_fraction": float(quiet_total),
            "joint_quiet_and_bad_A_B": [float(x) for x in joint_bad],
            "conditional_error_A_B": [round(float(x/quiet_total), 10) for x in joint_bad]},
        "designed_random_terminal_audit": {
            "identified_defect_efficiency": eta, "one_sided_tail": tail,
            "challenged_conditional_defect_fraction": target,
            "zero_report_sample_count_needed": n95,
            "354_direct_quiet_samples_if_they_existed_upper95": round(-math.expm1(math.log(tail)/354)/eta, 9)}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(compute(), indent=2, ensure_ascii=False) + "\n").encode()
    out = HERE / "independent_results.json"
    if args.check:
        if out.read_bytes() != payload:
            raise SystemExit("2246 independent results differ")
    else:
        out.write_bytes(payload)
    print("2246 independent verified", hashlib.sha256(payload).hexdigest()[:12])
