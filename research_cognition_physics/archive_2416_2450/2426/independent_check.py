"""Joint far views from escaping, antipodally paired null energy with isotropic second moments."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path

import numpy as np


# Coefficients of K_l(u), where u is the squared cosine to the source axis.
KERNEL = {
    4: ([-1, 8, -7], 24),
    6: ([1, -19, 51, -33], 64),
    8: ([-1, 34, -176, 286, -143], 128),
}
OBSERVERS = (F(0), F(1, 7), F(4, 7))


def band_ordinate(order, u, half_width=F(0)):
    numerator, denominator = KERNEL[order]
    value = F()
    for power, a in enumerate(numerator):
        moment = sum(F(math.comb(2 * power, 2 * j), 2 * j + 1)
                     * u ** (power-j) * half_width ** (2*j) for j in range(power + 1))
        value += a * moment / denominator
    return value


def projection_coefficients(rows):
    (a, b), (c, d), (e, f) = rows
    determinant = a*d - c*b
    return (e*d - c*f) / determinant, (a*f - e*b) / determinant


def angular_integral(u, coefficients, rotation=0.0):
    z, weights = np.polynomial.legendre.leggauss(16)
    phi = np.arange(64) * (2 * math.pi / 64)
    z = z[:, None]
    cosine_axis = np.sqrt(float(u))*z + np.sqrt(1-float(u))*np.sqrt(1-z*z)*np.cos(phi)
    density = np.ones_like(cosine_axis)
    for order, value in coefficients.items():
        p = np.zeros(order + 1)
        p[order] = 1
        density += float(value) * np.polynomial.legendre.legval(cosine_axis, p)
    weight = density * weights[:, None] / 128
    assert abs(weight.sum() - 1) < 2e-13 and density.min() >= -1e-14
    # Verify the *one-way* null kernel and actual angular moments without using pair cancellation.
    basis = np.broadcast_arrays(np.sqrt(1-z*z)*np.cos(phi), np.sqrt(1-z*z)*np.sin(phi), z)
    for i, v in enumerate(basis):
        assert abs(np.sum(weight*v)) < 2e-13
        for j, w in enumerate(basis):
            assert abs(np.sum(weight*v*w) - (1/3 if i == j else 0)) < 2e-13
    for order, value in coefficients.items():
        p = np.zeros(order + 1)
        p[order] = 1
        assert abs(np.sum(weight*np.polynomial.legendre.legval(cosine_axis, p))
                   - float(value)/(2*order + 1)) < 2e-13
    return np.sum(weight * (1 + z) * np.exp(2j*(phi-rotation)))


def run():
    views = {l: [band_ordinate(l, u) for u in OBSERVERS] for l in KERNEL}
    point_weights = projection_coefficients(list(zip(views[4], views[6])))
    assert point_weights == (F(-9, 7), F(-5, 2))
    octic_residual = views[8][2] - sum(x*y for x,y in zip(point_weights, views[8][:2]))
    assert octic_residual == F(117, 38416)
    perturbation = {4: F(81, 1232*4), 6: F(52, 77*4), 8: F(1, 4)}
    held = [sum(perturbation[l]*views[l][i] for l in perturbation) for i in range(3)]
    assert held == [0, 0, octic_residual / 4] and sum(map(abs, perturbation.values())) < 1
    for coefficients in ({4: F(1, 2)}, {4: F(2, 5), 6: F(-1, 4)}, perturbation):
        for i,u in enumerate(OBSERVERS):
            exact = float(sum(v * views[l][i] for l,v in coefficients.items()))
            for psi in (0, math.pi / 4, math.pi / 7):
                assert abs(angular_integral(u, coefficients, psi)
                           - np.exp(-2j*psi)*exact) < 2e-13
    width = F(1, 20)
    band_rows = [[band_ordinate(l, u, width) for l in (4, 6)] for u in OBSERVERS]
    w = projection_coefficients(band_rows)
    assert band_rows[1][0] == width**2/36 - F(7, 120)*width**4
    assert all(w[0]*band_rows[0][i]+w[1]*band_rows[1][i] == band_rows[2][i] for i in (0, 1))
    return {
        "scope": "asymptotic linear null flux; actual angles and detector response separately calibrated",
        "view_cosine_squared": [str(x) for x in OBSERVERS],
        "unit_multipole_plus_at_meridional_screens": {str(l): list(map(str,v)) for l,v in views.items()},
        "point_predict_third_from_first_two": list(map(str, point_weights)),
        "P8_density_perturbation_keeping_two_reference_views": {str(l): str(v) for l,v in perturbation.items()},
        "new_point_readouts_in_perturbed_sky": list(map(str, held)),
        "band_half_width_in_cosine": str(width),
        "band_rows_l4_l6": [list(map(str,row)) for row in band_rows],
        "band_training_to_third_exact": list(map(str,w)),
        "band_training_to_third_numeric": [round(float(x), 12) for x in w],
        "ideal_P4_zero_ring_F4_leak_in_finite_band": float(band_rows[1][0]),
        "cross_polarisation_and_direct_angular_integral_verified": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    data = (json.dumps(run(), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if args.check:
        if data != path.read_bytes():
            raise SystemExit("2426 independent results differ")
    else:
        with path.open("xb") as output:
            output.write(data)
    print("2426 independent", hashlib.sha256(data).hexdigest()[:12])
