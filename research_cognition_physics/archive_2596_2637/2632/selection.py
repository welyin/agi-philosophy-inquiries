"""Derive the anomaly rows from the irreducible exterior blocks and check rank over Q."""

import itertools
from fractions import Fraction
from math import comb


def rank(rows):
    matrix = [list(map(Fraction, row)) for row in rows]
    index = 0
    for col in range(len(rows[0])):
        pivot = next((j for j in range(index, len(matrix)) if matrix[j][col]), None)
        if pivot is None:
            continue
        matrix[index], matrix[pivot] = matrix[pivot], matrix[index]
        scale = matrix[index][col]
        matrix[index] = [x / scale for x in matrix[index]]
        for j, row in enumerate(matrix):
            if j != index:
                mult = row[col]
                matrix[j] = [x - mult * y for x, y in zip(row, matrix[index])]
        index += 1
    return index


def verify():
    # A block is labelled by its counts of the original three and two addresses.
    menu = set()
    for a, b in itertools.product(range(4), range(3)):
        color = (1, 3, -3, 1)[a]
        weak = comb(2, b)
        charge = -2 * a + 3 * b
        menu.add((color, weak, charge))
    oriented = [(3, 2, 1), (-3, 1, -4), (-3, 1, 2), (1, 2, -3), (1, 1, 6)]
    conjugates = {(-color if abs(color) == 3 else 1, weak, -charge) for color, weak, charge in oriented}
    assert menu == set(oriented) | conjugates | {(1, 1, 0)}
    anomaly_columns = []
    for color, weak, charge in oriented:
        d = abs(color)
        sign = (1 if color == 3 else -1) if d == 3 else 0
        anomaly_columns.append((sign * weak, (d == 3) * weak * charge,
                                (weak == 2) * d * charge, d * weak * charge ** 3,
                                d * weak * charge))
    rows = list(zip(*anomaly_columns))
    assert rank(rows[:4]) == 4 and rank(rows) == 4
    assert all(sum(row) == 0 for row in rows)
    assert sum(abs(c) for c, w, _ in oriented if w == 2) % 2 == 0
    extra = (-9, -5, -1, 7, 8)
    assert sum(extra) == sum(y ** 3 for y in extra) == 0
    assert all(-y not in extra for y in extra)
    return {"number_of_conjugate_pairs_in_menu": 5,
            "pure_gauge_rank": 4,
            "primitive_kernel_in_Q_u_d_L_e_order": [1] * 5,
            "exotic_outside_menu_integer_hypercharges": list(extra)}
