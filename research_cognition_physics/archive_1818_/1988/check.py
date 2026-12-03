"""Bell-frame analysis of the printed cavity data; no shot counts inferred."""
import argparse
import hashlib
import json
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ONE = Q(1)


def blind_bounds(weights, fidelities, target):
    matched = weights[target] * fidelities[target]
    other_errors = sum(p * (1 - f) for i, (p, f) in enumerate(zip(weights, fidelities))
                       if i != target)
    return matched, matched + other_errors


def witness_rows(fidelities, target, maximize):
    """Bell-basis probabilities of explicit positive, normalized branch states."""
    rows = []
    for i, fidelity in enumerate(fidelities):
        if maximize and i != target:
            other = target
        else:
            other = next(j for j in range(4) if j != i and j != target)
        row = [Q(0)] * 4
        row[i], row[other] = fidelity, 1 - fidelity
        assert sum(row) == 1 and min(row) >= 0
        rows.append(row)
    return rows


def calculate(data):
    branches = data["branches"]
    names = [r["bell"] for r in branches]
    target = names.index("Phi+")
    p = [Q(r["frequency_percent"], 100) for r in branches]
    f = [Q(r["target_fidelity_percent"], 100) for r in branches]
    assert sum(p) == 1
    corrected = sum(w * a for w, a in zip(p, f))
    limits = [blind_bounds(p, f, j) for j in range(4)]
    states = [witness_rows(f, target, opt) for opt in (False, True)]
    for j, rows in enumerate(states):
        assert sum(w * row[target] for w, row in zip(p, rows)) == limits[target][j]

    # A vertex on the probability slice of the box has at least three active
    # faces. With four equal half-widths centred at a normalized p, the last
    # deviation is therefore also at one of its two endpoints.
    eps = Q(data["rounding_half_width_percent"]) / 100
    offsets = list(product((-eps, eps), repeat=4))
    p_vertices = [[w + d for w, d in zip(p, offs)] for offs in offsets if sum(offs) == 0]
    f_vertices = [[a + d for a, d in zip(f, offs)] for offs in offsets]
    assert len(p_vertices) == 6 and len(f_vertices) == 16
    aligned, lower, upper, best = [], [], [], []
    for weights, fidelities in product(p_vertices, f_vertices):
        aligned.append(sum(w * a for w, a in zip(weights, fidelities)))
        lo, hi = blind_bounds(weights, fidelities, target)
        lower.append(lo)
        upper.append(hi)
        best.append(max(blind_bounds(weights, fidelities, j)[1] for j in range(4)))

    on = data["feedback_on"]
    F = Q(on["bell_fidelity_percent"], 100)
    dF = Q(on["reported_width_percent"], 100)
    zz, zi, iz = (Q(on[key]) for key in ("ZZ", "ZI", "IZ"))
    transverse = 4 * F - 1 - zz
    diagonal = [(1 + a*zi + b*iz + a*b*zz) / 4 for a, b in product((1,-1), repeat=2)]
    assert min(diagonal) >= 0 and sum(diagonal) == 1
    assert corrected > Q(1, 2) > max(best)
    return {
        "frame_weighted_fidelity": corrected,
        "active_minus_frame": F - corrected,
        "frame_rounding_only": [min(aligned), max(aligned)],
        "blind_by_fixed_bell_target": dict(zip(names, limits)),
        "blind_Phi_plus_rounding_only": [min(lower), max(upper)],
        "max_upper_fixed_bell_with_rounding": max(best),
        "attaining_Phi_plus_min_max_bell_probabilities": states,
        "feedback_on": {
            "XX_minus_YY": transverse,
            "real_rho_00_11": transverse / 4,
            "ZZ_total_absolute_error_room_after_one_reported_F_width": transverse - 1 - 4*dF,
            "Z_only_probabilities_00_01_10_11": diagonal,
            "Z_only_F_Phi_plus": (diagonal[0] + diagonal[3])/2
        }
    }


def serialize(value):
    return json.dumps(value, indent=2, ensure_ascii=False, default=float) + "\n"


def main():
    opts = argparse.ArgumentParser()
    opts.add_argument("--check", action="store_true")
    expected = serialize(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    path = HERE/"results.json"
    if opts.parse_args().check:
        if path.read_text(encoding="utf-8") != expected:
            raise SystemExit("Stored results differ")
    else:
        path.write_text(expected, encoding="utf-8")
    print("1988", hashlib.sha256(expected.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
