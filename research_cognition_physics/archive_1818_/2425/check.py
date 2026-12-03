"""Recompute two emissions from the published finite inventory of round 2421."""
import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def ray_amplitude(direction, axis):
    """TT strain plus+i cross in units of 2GE/(Rc^4) for an antipodal pair."""
    sight = np.asarray(direction, dtype=float)
    sight /= np.linalg.norm(sight)
    ex = np.array([1.0, 0.0, 0.0])
    screen_x = ex - sight * (ex @ sight)
    screen_x /= np.linalg.norm(screen_x)
    screen_y = np.cross(sight, screen_x)
    amplitude = 0j
    for ray in [np.array(axis), -np.array(axis)]:
        z = screen_x @ ray + 1j * (screen_y @ ray)
        amplitude += 0.5 * z ** 2 / (1.0 - sight @ ray)
    return amplitude


def find_population(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "N_by_sign_k1_k2":
                return value
            found = find_population(value)
            if found is not None:
                return found
    return None


def law(pop, reused):
    counts = Counter()
    for sign, table in pop.items():
        for k1, row in enumerate(table):
            for k2, times in enumerate(row):
                if not times:
                    continue
                for a, b in product([-1, 1], repeat=2):
                    steps = (a * k1, -(a if reused else b) * k2)
                    counts[(int(sign), k1, k2, a, b, *steps)] += Fraction(times, 4)
    return counts


def marginal(law_counts, indices):
    out = Counter()
    for key, count in law_counts.items():
        out[tuple(key[j] for j in indices)] += count
    return out


def evaluate(law_counts):
    total = sum(law_counts.values())
    moments = Counter()
    for (sign, k1, k2, a, b, d1, d2), count in law_counts.items():
        moments["mean"] += count * (d1 + d2) / total
        moments["second"] += count * (d1 + d2) ** 2 / total
        moments["cross"] += count * d1 * d2 / total
        if sign == 1 and k1 == 1 and a == 1:
            moments["early_weight"] += count
            moments["early_numerator"] += count * d2
        if sign == 1 and k1 == k2 == 1:
            moments["double_weight"] += count
            if abs(d1 + d2) > 1:
                moments["holdout_weight"] += count
    assert moments["mean"] == 0
    return {
        "cross": str(moments["cross"]), "variance": str(moments["second"]),
        "future_mean_if_positive_first_one_first_x":
            str(moments["early_numerator"] / moments["early_weight"]),
        "double_one_in_all": str(moments["double_weight"] / total),
        "tagged_and_large_in_all": str(moments["holdout_weight"] / total),
        "large_given_tag": str(moments["holdout_weight"] / moments["double_weight"]),
    }


def late_partner():
    # On two successful pairs the local Z measurement has prepared |a,b> remotely.
    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    out = {}
    for name, unitary in [("Z", np.eye(2)), ("X", hadamard)]:
        conditional = np.zeros(2)
        denominators = np.zeros(2)
        for a, b, j, k in product(range(2), repeat=4):
            weight = abs(unitary[j, a] * unitary[k, b]) ** 2 / 4
            unequal_late = int(j != k)
            denominators[unequal_late] += weight
            conditional[unequal_late] += weight * (a != b)
        assert np.allclose(denominators, [.5, .5])
        assert np.isclose(conditional.sum(), .5)
        out[name + "_equal_unequal"] = np.round(conditional / denominators, 12).tolist()
    return out


def compute():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    base = json.loads((HERE / cfg["old_results"]).read_text(encoding="utf-8-sig"))
    pop = find_population(base)
    assert pop is not None
    if isinstance(pop, list):
        pop = dict(zip([-1, 0, 1], pop, strict=True))
    common, fresh = law(pop, True), law(pop, False)
    assert sum(common.values()) == sum(fresh.values()) == cfg["launches"]
    assert marginal(common, range(5)) == marginal(fresh, range(5))
    for time in (5, 6):
        assert marginal(common, (0, 1, 2, time)) == marginal(fresh, (0, 1, 2, time))
    a, b = evaluate(common), evaluate(fresh)
    assert Fraction(a["cross"]) == Fraction(-384, 38092)
    assert Fraction(b["variance"]) - Fraction(a["variance"]) == Fraction(768, 38092)
    assert Fraction(b["tagged_and_large_in_all"]) == Fraction(168, 38092)
    assert Fraction(a["future_mean_if_positive_first_one_first_x"]) == Fraction(-30,119)
    axes = [(1, 0, 0), (0, 1, 0)]
    z, oblique = [[ray_amplitude(line, axis) for axis in axes]
                  for line in cfg["detector_directions"]]
    assert np.allclose(z, [1, -1])
    assert np.allclose(oblique, [1, -.5 - 1j * np.sqrt(3) / 2])
    for k1, k2 in product(range(3), repeat=2):
        value = oblique[0] * k1 + oblique[1] * k2
        assert np.allclose([value.real - value.imag / np.sqrt(3),
                            -2 * value.imag / np.sqrt(3)], [k1,k2])
        assert np.isclose(k1-k2, value.real + value.imag / np.sqrt(3))
    return {"round": 2425, "all_starts": cfg["launches"], "reuse": a, "fresh": b,
            "paired_bell_XZ": late_partner(),
            "oblique_y_amplitude": [-.5, round(oblique[1].imag, 12)],
            "same_energy_rail_and_single_pulse_marginals": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = (json.dumps(compute(), indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    destination = HERE / "results.json"
    if args.check or destination.exists():
        if json.loads(destination.read_bytes()) != json.loads(output):
            raise SystemExit("saved result differs")
    else:
        destination.write_bytes(output)
    print("PASS", hashlib.sha256(destination.read_bytes()).hexdigest()[:12])
