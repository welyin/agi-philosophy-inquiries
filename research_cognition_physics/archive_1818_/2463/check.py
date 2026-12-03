"""Enumerate every paid launch, including late routes that deliver no heat."""

import argparse
from fractions import Fraction
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def compute():
    spec = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    radius = Fraction(spec["radius"])
    offset = Fraction(spec["offset"])
    weight = Fraction(spec["arm_weight_per_packet"])
    probability = [Fraction(x) for x in spec["bath_selection_probabilities"]]
    both = probability[0] * probability[1]
    s = (offset / radius) ** 2
    even = (1 + s**2) / (1 - s**2) ** 2
    odd = 2 * s / (1 - s**2) ** 2
    cross_coefficient = 2 * weight**2 / (radius**2 + offset**2) ** 2
    settings = {}
    for same_direction in (True, False):
        mean_area = mean_cross = measured_cross = Fraction(0)
        heat_only_area = mean_bath = mean_total = Fraction(0)
        exclusive_receipts = {}
        for first in (0, 1):
            second = first if same_direction else 1 - first
            spare = 2 - first - second
            u = weight * (first + second)
            v = weight * (first - second)
            area = 1 - 2 * u / radius**2 + (even * u**2 + odd * v**2) / radius**4
            mean_area += area / 2
            mean_cross += Fraction(first * second, 2)
            # With exactly one bath open, the marginal heat record is all one sees.
            for arm, value in enumerate((first, second)):
                key = f"{arm}:{value}"
                exclusive_receipts[key] = exclusive_receipts.get(key, 0) + Fraction(1, 4)
            for gate0 in (0, 1):
                for gate1 in (0, 1):
                    mass = Fraction(1, 2)
                    for gate, p in zip((gate0, gate1), probability):
                        mass *= p if gate else 1 - p
                    h0, h1 = gate0 * first, gate1 * second
                    work = first + second - h0 - h1
                    assert h0 + h1 + work + spare == spec["source_energy_per_launch_in_packet_units"]
                    first_est = h0 / probability[0] + h1 / probability[1]
                    square_est = h0**2 / probability[0] + h1**2 / probability[1]
                    cross_est = h0 * h1 / both
                    reconstructed = (1 - 2 * weight * first_est / radius**2
                                     + (even + odd) * weight**2 * square_est / radius**4
                                     + cross_coefficient * cross_est)
                    heat_only_area += mass * reconstructed
                    mean_bath += mass * (h0 + h1)
                    measured_cross += mass * cross_est
                    mean_total += mass * (h0 + h1 + work + spare)
        assert mean_area == heat_only_area and mean_cross == measured_cross
        settings["together" if same_direction else "opposite"] = {
            "area_fraction": str(mean_area), "area_from_late_heat": str(heat_only_area),
            "joint_crossing_moment": str(mean_cross), "joint_from_late_heat": str(measured_cross),
            "mean_heat_in_named_baths": str(mean_bath), "total_energy_all_receivers": str(mean_total),
            "exclusive_gate_distribution": {key: str(val) for key, val in sorted(exclusive_receipts.items())}
        }
    one, two = settings.values()
    assert one["exclusive_gate_distribution"] == two["exclusive_gate_distribution"]
    gap = Fraction(one["area_fraction"]) - Fraction(two["area_fraction"])
    assert gap == cross_coefficient / 2
    return {"settings": settings, "paired_inclusion": str(both),
            "difference_relative_to_free_area": str(gap), "difference_ppm": float(10**6 * gap)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    path = HERE / "results.json"
    result = compute()
    if parser.parse_args().check:
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise SystemExit("Saved result differs from enumeration.")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("2463 exact area contrast (ppm):", result["difference_ppm"])
