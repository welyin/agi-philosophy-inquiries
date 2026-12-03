"""Independent annular energy, angular aperture and frequency-mixture checks."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def quadrature(low, high, nodes=64):
    q, w = np.polynomial.legendre.leggauss(nodes)
    return (low + high + (high - low) * q) / 2, w * (high - low) / 2


def annulus_energy():
    r, wr = quadrature(1., 2.)
    # A unit quadrupolar potential r^2 cos(2 theta)/2 in r<=1.
    shape = (16. / r ** 2 - r ** 2) / 30
    derivative = (-32. / r ** 3 - 2*r) / 30
    external = np.pi * np.dot(wr, r * derivative ** 2 + 4 * shape ** 2 / r)
    assert np.isclose(external, 17 * np.pi / 30)
    return external / np.pi + .5


def aperture(angular, x, count):
    r, wr = quadrature(0., 1., count)
    z = 2 * x * r[:, None] * r[None, :]
    # Fourier coefficient of the two-dimensional Fresnel kernel gives i^(-ell)*J_ell.
    arg = np.arange(160) * (2 * np.pi / 160)
    bessel = np.mean(np.exp(1j * (angular * arg - z[:, :, None] * np.sin(arg))), axis=2)
    weight = np.sqrt(wr * r)
    matrix = 2 * x * weight[:, None] * bessel * weight[None, :]
    singular = np.linalg.svd(matrix, compute_uv=False)[0]
    hs = np.sqrt(np.sum(abs(matrix) ** 2))
    bound = x ** (angular + 1) / math.factorial(angular + 1)
    assert singular <= hs + 2e-14 and hs <= bound + 2e-14
    return float(singular), float(hs)


def run():
    area_coefficient = annulus_energy()
    assert math.isclose(area_coefficient, 16 / 15)
    spectra = {}
    for ell in [0, 1, 2]:
        largest, hs = aperture(ell, 1., 48)
        coarse, _ = aperture(ell, 1., 24)
        assert abs(largest - coarse) < 2e-13
        spectra[str(ell)] = {"largest": round(largest, 9), "HS": round(hs, 9),
                             "angular_upper_bound": 1 / math.factorial(ell + 1)}
    weights = np.array([.75, .25])
    frequencies = np.array([.1, 3.7])
    assert np.isclose(weights @ frequencies, 1)
    capped = weights @ np.minimum(1, frequencies)
    assert np.isclose(capped, 13 / 40)
    a, c = 3.2, 1.7
    target_frequency = (2 * math.sqrt(2) * a * c ** 2) ** (1/3)
    energy = lambda omega: a * (c / omega) ** 2 + omega / math.sqrt(2)
    minimum = 1.5 * (a * c ** 2) ** (1/3)
    assert np.isclose(energy(target_frequency), minimum)
    assert all(energy(s * target_frequency) > minimum for s in [.5, .9, 1.1, 2])
    return {"energy_integral_over_pi_gamma2_R4": round(area_coefficient, 10),
            "fixed_angular_mode_x_equals_one": spectra, "frequency_mean": 1,
            "frequency_clipped_aperture_bound": round(capped, 6),
            "two_disk_probabilities_required": .9,
            "ell_1_probability_sum_upper_bound": 1.5,
            "energy_lower_bound_example": round(minimum, 9)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run()
    out = HERE / "independent_results.json"
    if args.check:
        assert json.loads(out.read_text(encoding="utf-8")) == data
    else:
        out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("2642 independent", hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12])
