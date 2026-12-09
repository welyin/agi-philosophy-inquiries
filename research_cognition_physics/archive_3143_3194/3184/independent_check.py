"""Check circle zero-mode force ratios, pressure degeneracy and SI charge scale."""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path


OUTPUT = Path(__file__).with_name("independent_results.json")
SIGNATURE = (-1, 1, 1, 1, 1)


def basis_tensor(i, j):
    tensor = [[0] * 5 for _ in range(5)]
    tensor[i][j] = tensor[j][i] = 1
    return tensor


def exchange(left, right, dimension):
    signature = SIGNATURE[:dimension]
    contraction = sum(a * b * left[i][j] * right[i][j]
                      for i, a in enumerate(signature) for j, b in enumerate(signature))
    trace_l = sum(a * left[i][i] for i, a in enumerate(signature))
    trace_r = sum(a * right[i][i] for i, a in enumerate(signature))
    return contraction - Fraction(1, dimension - 2) * trace_l * trace_r


def parts(left, right):
    def scalar_source(tensor):
        return sum(a * tensor[i][i] for i, a in enumerate(SIGNATURE[:4])) - 2 * tensor[4][4]

    tensor = exchange(left, right, 4)
    vector = 2 * sum(a * left[i][4] * right[i][4] for i, a in enumerate(SIGNATURE[:4]))
    scalar = Fraction(1, 6) * scalar_source(left) * scalar_source(right)
    return tensor, vector, scalar


def rest_source(energy, p5, stress55):
    source = [[0] * 5 for _ in range(5)]
    source[0][0] = energy
    source[0][4] = source[4][0] = p5
    source[4][4] = stress55
    return source


def relative_parts(left, right):
    values = parts(left, right)
    return [float(value / values[0]) for value in values]


def compute():
    basis = [basis_tensor(i, j) for i in range(5) for j in range(i, 5)]
    for left in basis:
        for right in basis:
            assert exchange(left, right, 5) == sum(parts(left, right))
    plus, minus = rest_source(1, 1, 1), rest_source(1, -1, 1)
    same, opposite = relative_parts(plus, plus), relative_parts(plus, minus)
    assert same == [1, -4, 3] and opposite == [1, 4, 3]

    samples = {}
    for x in [0, 0.1, 1, 5, 20]:
        yukawa_force = (1 + x) * math.exp(-x)
        same_force, opposite_force = -3 + 3 * yukawa_force, 5 + 3 * yukawa_force
        samples[str(x)] = {"same": round(same_force, 12), "opposite": round(opposite_force, 12)}
        assert math.isclose((opposite_force - same_force) / 2, 4)

    mixed_beams = relative_parts(rest_source(4, 2, 4), plus)
    beam_and_dust = relative_parts(rest_source(4, 2, 2), plus)
    assert sum(mixed_beams) == 2 and sum(beam_and_dust) == 1
    neutral_dust = rest_source(1, 0, 0)
    assert sum(parts(neutral_dust, neutral_dust)) / exchange(neutral_dust, neutral_dust, 4) == Fraction(4, 3)

    h, c = 6.62607015e-34, 299792458
    g, alpha = 6.67430e-11, 7.2973525643e-3
    electron, proton = 9.1093837139e-31, 1.67262192595e-27
    mass_squared = alpha * h * c / (2 * math.pi * g)
    return {
        "basis_pairs_exact": len(basis) ** 2,
        "massless_relative_attractive_kernel_tensor_vector_scalar": {"same": same, "opposite": opposite},
        "radion_mass_times_distance_vs_relative_inward_force": samples,
        "same_energy_same_charge_vs_positive_probe": {
            "counterpropagating_beams": mixed_beams, "beam_plus_neutral_five_dimensional_dust": beam_and_dust
        },
        "geometric_G_equals_CODATA_G": {
            "electric_over_newtonian_ee": mass_squared / electron ** 2,
            "electric_over_newtonian_ep": mass_squared / (electron * proton),
            "electric_over_newtonian_pp": mass_squared / proton ** 2,
            "mass_bound_kg_for_one_elementary_charge": math.sqrt(mass_squared) / 2,
            "charge_mass_deficit_factor_electron": math.sqrt(mass_squared) / (2 * electron),
            "relative_standard_uncertainty_dominated_by_G": 0.00015 / 6.67430
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute()
    if args.check:
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != result:
            raise SystemExit("Saved independent results differ")
        print("PASS: 225 exact contractions, force reversals, radius pressure and CODATA scale")
    else:
        OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
