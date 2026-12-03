"""A common-clock, fixed-screen phase invariant for independent species."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def transfer(energy, mass, fluence_shift, phase_origin, time_origin):
    omega = (energy + math.sqrt(energy ** 2 - mass ** 2)) / math.sqrt(2)
    return cmath.exp(1j * (omega * fluence_shift / 2 + phase_origin + energy * time_origin))


def compare(mass, fluence, mismatch):
    energies = [1.25, 1.50, 1.75]
    ratios = []
    for e in energies:
        photon = transfer(e, mass, fluence, .21, -.36)
        matter = transfer(e, mass, (1 + mismatch) * fluence, -.87, .14)
        ratios.append(matter / photon)
    return ratios[0] * ratios[2] / ratios[1] ** 2


def check_determinant():
    metric = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    for pump in (.0, .77, -1.22):
        base = metric.copy()
        base[0, 2] = pump
        base[2, 0] = -pump
        sym = (np.linalg.inv(base) + np.linalg.inv(base).T) / 2
        expected = metric.copy()
        expected[1, 1] = -pump ** 2
        assert np.allclose(sym, expected) and np.isclose(np.linalg.det(base), -1)
        vector = np.array([.15, -.37, .11])
        photon = np.block([[base, vector[:, None]], [-vector[None, :], np.ones((1, 1))]])
        matter = base + np.outer(vector, vector)
        assert np.isclose(np.linalg.det(photon), np.linalg.det(matter))
        assert np.isclose(np.linalg.det(matter), np.linalg.det(base) * (1 + vector @ sym @ vector))


def run():
    check_determinant()
    mass, fluence, mismatch = 1., 2., 1.2
    curvature = (3 + math.sqrt(33) - 4 * math.sqrt(5)) / (4 * math.sqrt(2))
    universal = compare(mass, fluence, 0.)
    rival = compare(mass, fluence, mismatch)
    predicted = mismatch * fluence * curvature / 2
    assert abs(universal - 1) < 3e-15
    assert abs(rival - cmath.exp(1j * predicted)) < 4e-15
    assert abs(predicted) > .04
    assert abs(compare(0., fluence, mismatch) - 1) < 2e-15
    return {"common_coefficient_phase": round(cmath.phase(universal), 12),
            "physical_clock_energies": [1.25, 1.50, 1.75],
            "omega_second_difference": round(curvature, 12),
            "alternative_phase": round(cmath.phase(rival), 12),
            "per_processed_tone_half_gap_bound": round(abs(predicted) / 8, 12),
            "common_nuisance_rejected": "constant phase plus linear time shift in physical frequency"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = run()
    path = HERE / "independent_results.json"
    if args.check:
        assert report == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("2639 independent", hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()[:12])
