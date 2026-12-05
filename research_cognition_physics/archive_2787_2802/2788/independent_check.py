"""Count exact energy shells and reconstruct the thirteen-box exchange and a correlated control."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


LEVELS = (0, 5, 13)
LEFT = (1,)*13
RIGHT = (0,)*8 + (2,)*5


def shell_counts(count):
    grouped = defaultdict(list)
    for zero in range(count+1):
        for one in range(count-zero+1):
            two = count-zero-one
            grouped[5*one+13*two].append((zero, one, two))
    return grouped


def transfer(source):
    if source == LEFT:
        tag, final = 1, RIGHT
    elif source == RIGHT:
        tag, final = 2, LEFT
    else:
        return source, 0
    cells = list(source)
    balance = high = 0
    energy_in = sum(LEVELS[val] for val in cells)
    for goal, order in [(tuple(0 for _ in cells), range(13)), (final, reversed(range(13)))]:
        for index in order:
            while cells[index] != goal[index]:
                current = cells[index]
                cells[index] += 1 if current < goal[index] else -1
                balance += LEVELS[current] - LEVELS[cells[index]]
                assert 0 <= balance <= energy_in
                assert sum(LEVELS[val] for val in cells) + balance == energy_in
                high = max(high, balance)
    recomputed = 1 if tuple(cells) == RIGHT else 2
    assert tag ^ recomputed == 0 and balance == 0
    return tuple(cells), high


def normalized(values):
    return [x/sum(values) for x in values]


def product_excess(b):
    return b[1]**13 - b[0]**8 * b[2]**5


def run():
    here = Path(__file__).resolve().parent
    first = json.loads((here.parent / "2787" / "inputs.json").read_text(encoding="utf-8"))
    assert math.isclose(first["low_gap"]/first["money_unit"], LEVELS[1])
    assert all(len(members) == 1 for n in range(1, 13) for members in shell_counts(n).values())
    shells = shell_counts(13)
    assert set(shells[65]) == {(0, 13, 0), (8, 0, 5)}
    assert shells[33] == [(8, 4, 1)]
    for source, expected in [(LEFT, RIGHT), (RIGHT, LEFT)]:
        reverse, high = transfer(source)
        assert reverse == expected and high == 65 and transfer(reverse)[0] == source
    # A different order of the same populations is a physically distinct non-addressed word.
    other = RIGHT[::-1]
    assert transfer(other) == (other, 0)
    gibbs = normalized([first["low_reference_ratio"]**(x/5) for x in LEVELS])
    pure_shell_marginal = [8/13, 4/13, 1/13]
    mixed = [(g+3*s)/4 for g,s in zip(gibbs, pure_shell_marginal)]
    marginal_deviation = product_excess(mixed)
    assert abs(product_excess(gibbs)) < 1e-19 and marginal_deviation > 1e-10
    # Both monitored words have zero conditional weight in energy shell 33.
    actual_left = 0.25*gibbs[1]**13
    actual_right = 0.25*gibbs[0]**8*gibbs[2]**5
    assert abs(actual_left-actual_right) < 1e-19
    assert math.isclose(mixed[1]/mixed[0], first["low_reference_ratio"])
    beta_low = -math.log(mixed[1]/mixed[0]) / 2
    beta_high = -math.log(mixed[2]/mixed[1]) / 3.2
    return {
        "first_nontrivial_copy_count_for_identical_closed_diagonal_words": 13,
        "payment_peak_energy_units": high*first["money_unit"],
        "thermal_word_probability": float(f"{gibbs[1]**13:.12g}"),
        "microcanonical_occupation_orbit_size": math.comb(13, 8)*math.comb(5, 1),
        "full_rank_correlated_state_word_excess": 0,
        "excess_after_replacing_joint_state_by_product_of_its_marginals": float(f"{marginal_deviation:.12g}"),
        "correlated_marginal_beta_low": round(beta_low, 12),
        "correlated_marginal_beta_high": round(beta_high, 12)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = run()
    outputs = Path(__file__).with_name("independent_results.json")
    if args.write:
        outputs.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    if args.check and json.loads(outputs.read_text(encoding="utf-8")) != report:
        raise SystemExit("independent thermal table differs")
    print(json.dumps(report, indent=2))
