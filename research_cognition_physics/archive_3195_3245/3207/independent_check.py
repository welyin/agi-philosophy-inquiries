"""An independent finite-window test of the monopole rotor readout."""
import argparse
import json
from pathlib import Path

import numpy as np


def rotor(separation, twice_m, shells, tilt):
    """Energies in B=hbar^2/(2I); basis of monopole angular eigenstates."""
    s = separation / 2
    m = twice_m / 2
    j = max(abs(s), abs(m)) + np.arange(shells, dtype=float)
    diagonal_cos = np.divide(m * s, j * (j + 1), out=np.zeros(shells), where=j != 0)
    ell = j[1:]
    off_cos = np.sqrt((ell**2 - m**2) * (ell**2 - s**2) /
                      (ell**2 * (4 * ell**2 - 1)))
    diag = j * (j + 1) - s**2 - tilt * diagonal_cos
    matrix = np.diag(diag) - tilt * (np.diag(off_cos, 1) + np.diag(off_cos, -1))
    return np.linalg.eigvalsh(matrix)


def compute():
    tilt = 0.1
    rows = {}
    for separation in [0, 1, 3, 5]:
        s = separation / 2
        twice_ms = range(-separation, separation + 1, 2)
        energies = sorted(float(rotor(separation, m, 20, tilt)[0]) for m in twice_ms)
        next_gap = separation + 2
        perturbation_bound = tilt**2 / (next_gap - 2 * tilt)
        for m, value in zip(reversed(list(twice_ms)), energies):
            projected = s - (tilt * m / (2 * (s + 1)) if s else 0)
            assert abs(value - projected) <= perturbation_bound
        check = [rotor(separation, m, 12, tilt)[0] for m in twice_ms]
        assert np.allclose(energies, sorted(check), atol=2e-13, rtol=0)
        rows[str(separation)] = {
            "orbital_ground_multiplicity": separation + 1,
            "successive_gaps_in_B": [separation + 2, separation + 4, separation + 6],
            "ratio_second_to_first": round((separation + 4) / (separation + 2), 9),
            "tilted_ground_cluster_in_B": [round(x, 10) for x in energies],
            "per_level_error_vs_first_order_at_most_B": round(perturbation_bound, 9),
        }
    # Gauge patch independent lowest-shell integral using x=cos(theta).
    x, w = np.polynomial.legendre.leggauss(48)
    for d in (1, 3, 5):
        for m2 in range(-d, d + 1, 2):
            rho = (1 + x)**((d + m2)//2) * (1 - x)**((d - m2)//2)
            expect = np.dot(w, x * rho) / np.dot(w, rho)
            assert abs(expect - m2 / (d + 2)) < 2e-13
    b = tilt**2 / (3 - 2 * tilt)
    width = rows["1"]["tilted_ground_cluster_in_B"]
    assert 2 * tilt/3 - 2*b < width[-1] - width[0] < 2 * tilt/3 + 2*b
    return {"tilt_in_B": tilt, "examples_by_absolute_D": rows,
            "D1_tilted_gap_enclosure_B_outward": [0.05952, 0.07382]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = compute()
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == output
    else:
        path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
