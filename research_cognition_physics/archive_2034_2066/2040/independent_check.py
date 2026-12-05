"""Radar on two terminal bath slots: area gaps, minimax scheduling, and recovery."""

import argparse
import hashlib
import itertools
import json
import math
import runpy
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
F = Fraction
FACES = range(4)
ALL_PAIRS = list(itertools.product(FACES, repeat=2))
BAD_SETS = list(itertools.combinations(FACES, 2))


def read(relative):
    return json.loads((STAGE / relative).read_text(encoding="utf-8-sig"))


def check_mirror(points, old, budget, volume):
    faces, areas, measured_volume = old["four_view"](points)
    assert math.isclose(measured_volume, volume, rel_tol=4e-8)
    surface = float(sum(areas))
    universal = math.sqrt(surface**2 / 4 + 54 * math.sqrt(3) * volume**2 / surface) - surface / 2
    gaps, bounds = [], []
    for omitted, (face, area) in enumerate(zip(faces, areas)):
        a, b, c = points[list(face)]
        normal = np.cross(b - a, c - a)
        projection = np.dot(points[omitted] - a, normal) / np.dot(normal, normal)
        reflected = points[omitted] - 2 * projection * normal
        six, _ = old["new_surface"](points, face, omitted, reflected)
        gap = float(six - surface)
        perimeter = sum(np.linalg.norm(points[i] - points[j]) for i, j in itertools.combinations(face, 2))
        # Use the independently specified geometry for the bound; the tested
        # readout above still reconstructs both surfaces from squared ranges.
        exact_model_area = float(np.linalg.norm(normal)) / 2
        floor = math.hypot(exact_model_area, 3 * perimeter * volume / (2 * exact_model_area)) - exact_model_area
        # Gram determinants of the skinny witness subtract nearly equal terms.
        assert gap + 2e-7 >= floor >= universal - 2e-7
        assert math.isclose(gap, surface - 2 * area, abs_tol=1e-8)
        gaps.append(gap)
        bounds.append(float(floor))
    assert 2 * budget < surface / 3
    return {
        "surface": surface, "volume": float(volume), "gaps": gaps,
        "face_specific_lower_bounds": bounds, "lower_bound_given_surface_and_volume": universal,
        "potentially_ambiguous_faces": [i for i, gap in enumerate(gaps) if gap <= 2 * budget],
        "zero_bins_of_nearest_grid_with_step_2E": [i for i, gap in enumerate(gaps) if round(gap / (2 * budget)) == 0],
    }


def thermal_decision(law, bad, energy):
    # Low terminal bit never reports extension. High is seen unless both seams are blind.
    table = {}
    blind = sum(w for (i, j), w in law.items() if i in bad and j in bad)
    for terminal in (0, 1):
        for initial, prob in enumerate(energy):
            for detect, chance in [(False, blind if terminal else F(1)), (True, 1 - blind if terminal else F(0))]:
                key = (2 * terminal - initial, detect)
                table.setdefault(key, [F(0), F(0)])[terminal] += prob * chance / 2
    error = sum(min(p) for p in table.values())
    assert error == blind / 32
    return blind, error, F(3, 4) - error / 4


def area_laws(energy):
    result = {}
    laws = {
        "common": {(i, i): F(1, 4) for i in FACES},
        "independent": {pair: F(1, 16) for pair in ALL_PAIRS},
        "without_replacement": {pair: F(1, 12) for pair in ALL_PAIRS if pair[0] != pair[1]},
    }
    for name, law in laws.items():
        triple = max(thermal_decision(law, bad, energy) for bad in BAD_SETS)
        result[name] = dict(zip(("worst_blind", "failure_phase_error", "full_gate_fidelity"), map(str, triple)))
    for i, j in ALL_PAIRS:
        assert sum(i in bad and j in bad for bad in BAD_SETS) == (3 if i == j else 1)
    for bad in BAD_SETS:
        good = sorted(set(FACES) - set(bad))
        partners = dict(zip(bad, good)) | dict(zip(good, bad))
        law = {(i, partners[i]): F(1, 4) for i in FACES}
        assert thermal_decision(law, bad, energy) == (0, 0, F(3, 4))
    result["matched_rank_pairing"] = dict(zip(result["common"], ("0", "0", "3/4")))
    return result


def rounded(item):
    if isinstance(item, dict):
        return {k: rounded(v) for k, v in item.items()}
    if isinstance(item, list):
        return [rounded(v) for v in item]
    return round(float(item), 8) if isinstance(item, (float, np.floating)) else item


def calculate():
    survey = runpy.run_path(str(STAGE / "../archive_1818_1854/1828/check.py"))
    points = np.array(read("../archive_1818_1854/1828/inputs.json")["survey_vertices"], dtype=float)
    nominal_budget = 10 * read("../archive_1818_1854/1828/results.json")["error_per_triangle_for_frozen_shape"]
    nominal = check_mirror(points, survey, nominal_budget, 4)
    h = 0.0001
    thin_raw = np.array([[-1, 0, 0], [1, 0, 0], [0, 1, h], [0, 1, -h]], dtype=float)
    factor = math.sqrt(nominal["surface"] / (2 * math.hypot(1, h) + 2 * math.sqrt(2) * h))
    thin = check_mirror(factor * thin_raw, survey, .01, factor**3 * 2 * h / 3)
    assert thin["zero_bins_of_nearest_grid_with_step_2E"] == thin["potentially_ambiguous_faces"] == [2, 3]
    assert nominal["potentially_ambiguous_faces"] == []
    raw = read("2038/inputs.json")["bath_probabilities_over_16"]
    energy = [F(raw[0], 16), F(raw[1] + raw[2], 16), F(raw[3], 16)]
    assert read("2038/results.json")["normal"]["conditional_failure_optimal_Q_correction_error"] == "1/32"
    return rounded({"nominal_radar_E": nominal_budget, "nominal": nominal, "thin_radar_E": .01,
                    "thin_witness": thin, "two_shell_policies": area_laws(energy),
                    "fair_bits_for_uniform_distinct_ordered_pair_mean": str(F(14, 3))})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    output = HERE / "independent_results.json"
    if args.check:
        if json.loads(output.read_text(encoding="utf-8")) != result:
            raise SystemExit("radar and thermal receipts differ")
    else:
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
