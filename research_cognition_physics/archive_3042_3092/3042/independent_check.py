"""Rank, finite-error certificates and isotope energy scales for round 3042."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path


# Order H,D,H2,HD,D2. Each row is products minus reactants.
R1 = [-1, 1, 0, 1, -1]  # H + D2 -> HD + D
R2 = [1, -1, -1, 1, 0]  # D + H2 -> HD + H
R0 = [2, 0, -1, 0, 0]   # H2 -> 2 H
R_HD = [1, 1, 0, -1, 0]
R_D2 = [0, 2, 0, 0, -1]
H_INVENTORY = [1, 0, 2, 1, 0]
D_INVENTORY = [0, 1, 0, 1, 2]
MOLECULE = [0, 0, 1, 1, 1]
DISSOCIATION = {"H2": (36118.06962, .00037), "HD": (36405.78366, .00036),
                "D2": (36748.36286, .00068)}  # inverse cm, 2009-10 determinations
C = 299792458.
PLANCK = 6.62607015e-34


def rank(rows):
    matrix = [list(map(Fraction, row)) for row in rows]
    pivots = 0
    for col in range(len(matrix[0])):
        hit = next((i for i in range(pivots, len(matrix)) if matrix[i][col]), None)
        if hit is None:
            continue
        matrix[hit], matrix[pivots] = matrix[pivots], matrix[hit]
        scale = matrix[pivots][col]
        matrix[pivots] = [v / scale for v in matrix[pivots]]
        for i, row in enumerate(matrix):
            if i != pivots:
                factor = row[col]
                matrix[i] = [v - factor * p for v, p in zip(row, matrix[pivots])]
        pivots += 1
    return pivots


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def calculate():
    assert rank([R1, R2]) == 2 and rank([R1, R2, R0]) == 3
    for row in (R1, R2, R0):
        assert dot(row, H_INVENTORY) == dot(row, D_INVENTORY) == 0
    assert rank([H_INVENTORY, D_INVENTORY, MOLECULE]) == 3
    assert [dot(row, MOLECULE) for row in (R1, R2, R0)] == [0, 0, -1]
    assert [a-b for a,b in zip(R0, R2)] == R_HD
    assert [a+b-c for a,b,c in zip(R0, R1, R2)] == R_D2
    def cm_cost(row):
        # Subtract atomic baseline, set molecular rest energies = -D0.
        parts = list(DISSOCIATION.values())
        return [round(-sum(row[i+2] * p[0] for i,p in enumerate(parts)), 8),
                round(sum(abs(row[i+2]) * p[1] for i,p in enumerate(parts)), 8)]
    delta_height = 1000.
    fractional_shift = 9.81 * delta_height / C**2
    edges = {label: {"nominal_Hz": center * (100*C),
                     "published_halfwidth_Hz": width * (100*C),
                     "nominal_height_increment_Hz": center * (100*C) * fractional_shift,
                     "two_independent_absolute_widths_Hz": (2+fractional_shift)*width*100*C}
             for label, (center,width) in DISSOCIATION.items()}
    return {"species": ["H","D","H2","HD","D2"], "ranks_without_and_with_dissociation": [2,3],
            "exchange_null_basis": [H_INVENTORY,D_INVENTORY,MOLECULE],
            "shared_molecular_offset_Hz": 1000,
            "reactions_R1_R2_R0_RHD_RD2_response_to_offset_Hz":
            [1000*dot(row,MOLECULE) for row in (R1,R2,R0,R_HD,R_D2)],
            "cost_and_input_box_cm_inverse":
            {name: cm_cost(row) for name,row in (("R1",R1),("R2",R2),
            ("H2_plus_D2_to_2HD",[a+b for a,b in zip(R1,R2)]))},
            "nominal_delta_lambda_1000m_g_9_81": fractional_shift,
            "spectroscopic_absolute_precision_and_conditional_height_example": edges,
            "interior_extra_force_max_N_for_1kHz_sine_squared": PLANCK*1000*math.pi/delta_height}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).resolve().with_name("independent_results.json")
    out = calculate()
    if args.write:
        path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif json.loads(path.read_text(encoding="utf-8")) != out:
        raise SystemExit("stored results disagree")
    print("3042 independent integer identities and molecular test scales verified.")
