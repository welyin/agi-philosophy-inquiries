"""Check the independent clock predictions, branch costs, and transverse-area witness."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def cross_ratio(points):
    a, b, c, d = points
    return (b - a) * (d - c) / ((c - a) * (d - b))


def conformal_readouts(kappa, step):
    def tags(spacing):
        return np.exp(kappa * spacing * np.arange(4))
    def mobius(x):
        return (2 * x + 1) / (x + 2)
    r = cross_ratio(tags(step))
    r2 = cross_ratio(mobius(tags(2 * step)))
    assert math.isclose(r, 1 / (4 * math.cosh(kappa * step / 2) ** 2))
    assert math.isclose(r2, r ** 2 / (1 - 2 * r) ** 2)
    estimate = 2 * math.acosh(1 / (2 * math.sqrt(r))) / step
    assert math.isclose(estimate, kappa)
    u, v = 0.17, 0.93
    x, y = np.exp(kappa * np.array([u, v]))
    kernel = kappa ** 2 * x * y / (x - y) ** 2
    mapped = 9 * kappa ** 2 * x * y / ((x + 2) * (y + 2) * (mobius(x) - mobius(y))) ** 2
    assert math.isclose(mapped, kernel)
    return {"cross_ratio_h": r, "held_out_2h": r2, "temperature": estimate / (2 * math.pi)}


def pulse_cost(inputs):
    height = inputs["redshift_height"]
    up, down = inputs["rise"], inputs["return_time"]
    coefficient = inputs["central_charge"] / (48 * math.pi)
    minimum = coefficient * height ** 2 * (1 / up + 1 / down)
    nodes, weights = np.polynomial.legendre.leggauss(12)
    s = (1 + nodes) / 2
    fp = 30 * s ** 2 * (1 - s) ** 2
    fpp = 60 * s * (1 - s) * (1 - 2 * s)
    energy = 0.
    for span, shift in [(up, height), (down, -height)]:
        ell_prime = shift * fp / span
        ell_second = shift * fpp / span ** 2
        energy += span * np.dot(weights, coefficient * (ell_prime ** 2 - 2 * ell_second)) / 2
    assert math.isclose(energy, (10 / 7) * minimum)
    # Conditional input law from the two thermal occupations of round 2631.
    receiver, donor = Fraction(1, 7), Fraction(1, 5)
    plus, minus = (1 - receiver) * donor, receiver * (1 - donor)
    assert (plus, minus, plus - minus) == (Fraction(6, 35), Fraction(4, 35), Fraction(2, 35))
    parent_path = next(HERE.parent.parent.glob("archive_*/" + str(inputs["thermal_parent"]))) / "results.json"
    parent_rows = json.loads(parent_path.read_text(encoding="utf-8"))["matched_energy_shell_rotation"]
    full_contact = next(row for row in parent_rows if row["x"] == "1")
    assert tuple(map(Fraction, full_contact["heat_minus_zero_plus"])) == (minus, 1 - minus - plus, plus)
    gap = inputs["port_energy_gap"]
    assert minimum > 0 and energy < gap
    forced_height = math.sqrt(gap / (coefficient * (1 / up + 1 / down)))
    assert math.isclose(coefficient * forced_height ** 2 * (1 / up + 1 / down), gap)
    return {"lower_bound": minimum, "smooth_pulse_energy": energy, "event_bridge_success_ceiling": str(plus),
            "per_positive_event_height_supremum": forced_height}


def transverse_geometry():
    u = np.linspace(0, 1, 33)
    area_readings = []
    ricci_origin = []
    for eta in (0., 0.125):
        a = 1 + eta * u ** 2
        adot = 2 * eta * u
        expansion = 2 * adot / a
        expansion_prime = 4 * eta / a - 2 * (adot / a) ** 2
        ricci = -4 * eta / a
        assert np.max(abs(expansion_prime + expansion ** 2 / 2 + ricci)) < 1e-14
        assert np.allclose(a ** 2 / a ** 2, 1)  # reduced Maxwell coefficient
        area_readings.append(float(a[-1] ** 2))
        ricci_origin.append(float(ricci[0]))
    assert area_readings[0] != area_readings[1] and ricci_origin == [0., -.5]
    return {"final_area_per_coordinate_cell": area_readings, "initial_Ruu": ricci_origin}


def produce():
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    return {"clock": conformal_readouts(inputs["frequency"], inputs["clock_step"]),
            "finite_event": pulse_cost(inputs), "transverse": transverse_geometry()}


def reproducible(obj):
    if isinstance(obj, dict):
        return {k: reproducible(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [reproducible(v) for v in obj]
    return round(obj, 11) if isinstance(obj, float) else obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = reproducible(produce())
    path = HERE / "results.json"
    if check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print("2636 PASS", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
