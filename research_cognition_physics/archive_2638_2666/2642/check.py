"""Finite quadrupole field energy and two-aperture bounds in a common unit system."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def annulus_and_pulse(k):
    # Independent numerical integration of the minimizing radial mode r^2 + const/r^2.
    nodes, weights = np.polynomial.legendre.leggauss(64)
    r = (1 + k) / 2 + (k - 1) * nodes / 2
    g = (r ** 2 - k ** 4 / r ** 2) / (1 - k ** 4)
    dg = (2 * r + 2 * k ** 4 / r ** 3) / (1 - k ** 4)
    integral = np.dot(weights, (dg ** 2 + 4 * g ** 2 / r ** 2) * r) * (k - 1) / 2
    assert math.isclose(integral, 2 * (k ** 4 + 1) / (k ** 4 - 1), rel_tol=1e-12)
    s = (nodes + 1) / 2
    fluence = np.dot(weights, (64 * s ** 3 * (1 - s) ** 3) ** 2) / 2
    exact = Fraction(4096 * math.factorial(6) ** 2, math.factorial(13))
    assert exact == Fraction(1024, 3003) and math.isclose(fluence, float(exact))
    return exact


def run():
    args = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    k, duration = args["radius_ratio"], args["duration"]
    pulse = annulus_and_pulse(k) * duration
    coefficient = (math.pi * args["field_scale"] ** 2 * args["gamma"] ** 2 * float(pulse)
                   / (2 * math.sqrt(2)) * (1 + (k ** 4 + 1) / (k ** 4 - 1)))
    confidence = 1 - 2 * args["aperture_miss"] - args["reference_tolerance"]
    C = coefficient * (2 * duration * confidence) ** 2  # Uses analytic B>=U.
    omega = math.sqrt(2) * C ** (1 / 3)
    total = 1.5 * C ** (1 / 3)
    assert math.isclose(C / omega ** 2 + omega / math.sqrt(2), total)
    for factor in np.geomspace(.1, 10, 101):
        w = factor * omega
        assert C / w ** 2 + w / math.sqrt(2) >= total - 1e-13
    records = json.loads((next(HERE.parent.parent.glob("archive_*/" + str(args["accepted_contact_parent"]))) /
                          "results.json").read_text(encoding="utf-8"))
    contact = next(row for row in records["matched_energy_shell_rotation"] if row["x"] == "1")
    p_plus = Fraction(contact["heat_minus_zero_plus"][2])
    minimum = math.ceil(total / args["positive_gap"])
    assert minimum == 3 and 2.036 < total < 2.037 and p_plus == Fraction(6, 35)
    return {"pulse_integral_over_duration": str(pulse / duration),
            "annulus_over_core_energy": str(Fraction(k ** 4 + 1, k ** 4 - 1)),
            "pump_lower_coefficient": round(coefficient, 11),
            "pump_bound_at_mean_omega_one": round(C, 11),
            "optimizing_mean_frequency_for_relaxed_bound": round(omega, 11),
            "energy_lower_bound": round(total, 11), "minimum_positive_gaps_needed": minimum,
            "three_contacts_upper_probability": str(p_plus ** minimum)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = run()
    path = HERE / "results.json"
    if check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print("2642 PASS", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
