"""Integer reaction ranks, charge-state cycles and a held-out source change."""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def rank(rows):
    table = [[Fraction(x) for x in row] for row in rows]
    count = 0
    for col in range(len(table[0])):
        pivot = next((i for i in range(count, len(table)) if table[i][col]), None)
        if pivot is None:
            continue
        table[count], table[pivot] = table[pivot], table[count]
        divisor = table[count][col]
        table[count] = [x / divisor for x in table[count]]
        for i in range(count + 1, len(table)):
            factor = table[i][col]
            table[i] = [x - factor * y for x, y in zip(table[i], table[count])]
        count += 1
    return count


def measured_box(row):
    center, minus, plus, systematic = row
    return [center - minus - systematic, center + plus + systematic]


def expected_box(row):
    center, minus, plus = row
    return [center - minus, center + plus]


def evaluate(data):
    comp = data["composition"]
    a, ho, dy = comp["A"], comp["Z_Ho"], comp["Z_Dy"]
    assert ho - dy == 1
    # Rows for neutral formation, and in order around the physical material loop.
    formation = [[a-ho, ho, -1, 0, 0, 0, 0, 0, 0],
                 [a-dy, dy, 0, -1, 0, 0, 0, 0, 0]]
    captures = [0, 0, 1, -1, 0, 0, 0, -1, 0]
    ionizes = [0, 0, 0, 1, -1, 0, -dy, 0, 0]
    decays = [0, 0, 0, 0, 1, -1, 0, 0, -1]
    recombines = [0, 0, -1, 0, 0, 1, dy, 0, 0]
    cycle = [captures, ionizes, decays, recombines]
    rows = formation + cycle
    charges = [[1, 1, a, a, a, a, 0, 0, 0],
               [0, 1, ho, dy, 0, 1, 1, 1, -1],
               [0, 0, 0, 0, dy, dy, -1, 0, 0]]
    assert all(sum(x*y for x, y in zip(row, charge)) == 0
               for row in rows for charge in charges)
    assert rank(rows) + rank(charges) == len(data["columns"])
    total = list(map(sum, zip(*cycle)))
    assert total == [0]*7 + [-1, -1]
    neutral_rank = rank([row[:4] for row in charges])

    rate = data["rate_comparison"]
    train = rate["train_SAGE_Ar37"]
    scale = train["measured"][0] / train["expected"][0]
    mlo, mhi = measured_box(train["measured"])
    xlo, xhi = expected_box(train["expected"])
    scale_bounds = [mlo / xhi, mhi / xlo]
    comparison = {}
    for zone in ["inner", "outer"]:
        row = rate["held_BEST_Cr51"][zone]
        xlo, xhi = expected_box(row["expected"])
        mlo, mhi = measured_box(row["measured"])
        plo, phi = scale_bounds[0]*xlo, scale_bounds[1]*xhi
        central = scale * row["expected"][0]
        comparison[zone] = {"prediction_center": central, "prediction_box": [plo, phi],
                            "measurement_box": [mlo, mhi],
                            "observed_minus_prediction": row["measured"][0] - central,
                            "relative_Cr_to_Ar_scale_box": [mlo/phi, mhi/plo]}
    src = data["source_energetics"]
    ho0, ho_width = src["neutral_Ho_EC_Q_keV"]
    ga, ga_width = src["Ga71_neutral_mass_gap_keV"]
    k, kw = src["historical_bare_Dy_K_Q_keV"]
    gamma = src["stored_Dy_gamma"]
    boost = gamma + math.sqrt(gamma**2 - 1)
    return {"input_columns": data["columns"], "cycle_sum": total,
            "rank_before_weak": rank(formation+[ionizes, recombines]),
            "rank_after_EC": rank(formation+[ionizes, recombines, captures]),
            "rank_both": rank(rows), "kernel_dimension": len(charges),
            "neutral_projected_dimension": neutral_rank,
            "rank_with_independent_sign_even": rank(rows + [[0]*7 + [1, -1]]),
            "kernel_B_L_Q": charges, "SAGE_common_scale": scale,
            "common_scale_box": scale_bounds, "held_out": comparison,
            "Ho_Ga_one_width_deficit_keV": ga-ga_width-ho0-ho_width,
            "Dy_forward_Doppler_factor": boost,
            "historical_K_branch_lab_E_upper_keV_at_one_width": boost*(k+kw)}


def main():
    args = argparse.ArgumentParser()
    action = args.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--write", action="store_true")
    options = args.parse_args()
    values = evaluate(json.loads((HERE/"inputs.json").read_text("utf-8")))
    result = HERE/"results.json"
    if options.write:
        result.write_text(json.dumps(values, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    else:
        assert values == json.loads(result.read_text("utf-8")), "saved results differ"
    print("3047 OK")


if __name__ == "__main__":
    main()
