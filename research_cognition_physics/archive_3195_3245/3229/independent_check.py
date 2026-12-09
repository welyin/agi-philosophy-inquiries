"""Thermal and curvature tests for free CFTs. Fractions throughout the mode sum."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path


HEAT = (1, F(7, 4), 2)
C = (F(1, 120), F(1, 40), F(1, 10))
A = (F(1, 360), F(11, 720), F(31, 180))
SPHERE_BULK = (-F(1, 90), -F(11, 180), -F(16, 45))
MODELS = {"eight_Weyl": (0, 8, 0), "twelve_scalar_one_Maxwell": (12, 0, 1)}


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def thermal_energy(counts, sqrt_x, nmax):
    """(U(T)-U(0)) R / (hbar*v), projected to physical Maxwell modes."""
    ns, nf, nv = counts
    x = sqrt_x**2
    total = F(0)
    for n in range(1, nmax + 1):
        q = x**n
        total += n * (ns * n**2 + 2 * nv * (n**2 - 1)) * q / (1 - q)
        q_f = q * sqrt_x
        total += F(2*n + 1, 2) * (2*nf*n*(n+1)) * q_f / (1 + q_f)
    # Per-n numerator <= 16(n+1)^3 x^n for either listed candidate.
    first = nmax + 1
    ratio_bound = x * F(first + 2, first + 1)**3
    assert ratio_bound < 1 and ns + 2*nf + 2*nv <= 16
    tail = 16 * (first + 1)**3 * x**first / ((1 - x) * (1 - ratio_bound))
    return total, tail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    null = (12, -8, 1)
    assert dot(null, HEAT) == dot(null, C) == dot(null, SPHERE_BULK) == 0
    assert dot(null, A) == F(1, 12)
    assert all(F(h, 45) - 4*c == b for h, c, b in zip(HEAT, C, SPHERE_BULK))
    rows = {}
    for name, content in MODELS.items():
        c = dot(content, C)
        row = {"g_thermal": str(dot(content, HEAT)), "c": str(c),
               "pi4_times_C_T": str(40*c), "a": str(dot(content, A)),
               "integrated_S4_trace": str(-4*dot(content, A)),
               "bulk_MI_sphere_log": str(dot(content, SPHERE_BULK))}
        for root in [F(1, 4), F(1, 2)]:
            energy, tail = thermal_energy(content, root, 32)
            assert tail < F(1, 10**12)
            row["energy_at_x_" + str(root**2)] = round(float(energy), 11)
            row["tail_bound_at_x_" + str(root**2)] = float(tail)
        rows[name] = row
    result = {"field_order": ["real_conformal_scalar", "Weyl", "Maxwell"],
              "primitive_equal_heat_equal_C_T_direction": list(null),
              "last_included_mode_n": 32, "candidates": rows}
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
        print("3229 independent verified")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
