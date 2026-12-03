"""A finite aperture phase need not identify the area inside one clock bin."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def run():
    # Midpoints on an even uniform grid, symmetric under a half-period shift.
    t = (np.arange(16384) + 0.5) / 16384
    f = np.sin(2 * math.pi * t) ** 3
    means = []
    for amp in (0., 0.5, 0.95, 0.999):
        inverse_square = 1 - amp * f
        a = 1 / np.sqrt(inverse_square)
        assert abs(np.mean(inverse_square) - 1.) < 1e-14
        assert np.all(inverse_square > 0)
        means.append(float(np.mean(a ** 2)))
        # Known polarization: the same unwrapped accumulated phase for every
        # frequency and every allowed transverse integer in a complete bin.
        for harmonic in (1, 2, 5):
            for omega in (0.71, 3., 5.4):
                phase_density = -(2 * np.pi * harmonic) ** 2 * inverse_square / (2 * omega)
                assert np.isclose(np.mean(phase_density), -(2 * np.pi * harmonic) ** 2 / (2 * omega))
    assert all(x < y for x, y in zip(means, means[1:]))
    assert means[-1] > 10
    # Anisotropic nonproportional scales test joint Jensen and the midpoint bracket.
    ax, ay = .61, -.37
    width = .8
    s = (t - .5) * width
    a = 1.4 * np.exp(ax * s)
    b = .83 * np.exp(ay * s)
    apparent = 1 / math.sqrt(np.mean(1 / a ** 2) * np.mean(1 / b ** 2))
    assert apparent < np.mean(a * b)
    spread = math.exp((abs(ax) + abs(ay)) * width / 2)
    assert apparent / spread <= 1.4 * .83 <= apparent * spread
    return {"resolved_inverse_square_in_every_complete_bin": 1,
            "mean_areas_at_fixed_full_bin_phases": [round(v, 9) for v in means],
            "anisotropic_jensen_lower": round(apparent, 9),
            "anisotropic_mean_area": round(float(np.mean(a * b)), 9)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run()
    path = HERE / "independent_results.json"
    if args.check:
        assert data == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print("2637 independent", hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12])
