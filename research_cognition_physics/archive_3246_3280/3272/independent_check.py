"""Independent subthreshold contour integral for a filled Wilson band, T=0."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent


def read(rel):
    return json.loads((HERE / rel).read_text(encoding="utf-8"))


T, R = read("../3264/results.json")["calibrated_hopping_and_wilson"]
MASS = read("../3264/inputs.json")["mass_rest_gap_half"]
C = read("../3264/inputs.json")["photon_speed"]
POLE = read("../3271/results.json")["integration_orders"]["48"]["qz_in_pi"]["0.0"]


def coefficients(k):
    mass = MASS + R * np.sum(1 - np.cos(k), axis=-1, keepdims=True)
    return np.concatenate((T * np.sin(k), mass), axis=-1)


def velocity(k, axis):
    v = np.zeros((*k.shape[:-1], 4))
    v[..., axis] = T * np.cos(k[..., axis])
    v[..., 3] = R * np.sin(k[..., axis])
    return v


def oriented_trace(k, shifted, first, last):
    # tr(Gamma4 Gamma1 Gamma2 Gamma3 Gamma5) = -4.
    d = coefficients(k)
    rows = np.stack((velocity(k, last), coefficients(shifted) - d,
                     velocity(k, first), d), axis=-2)
    return -4 * np.linalg.det(rows)


def direct_orbital_test(omega):
    # No Clifford trace identities or band projectors in this pointwise oracle.
    sx = np.array([[0, 1], [1, 0]])
    sy = np.array([[0, -1j], [1j, 0]])
    sz = np.diag([1, -1])
    eye = np.eye(4)
    gamma4 = -np.kron(sy, np.eye(2))
    matrices = np.stack([np.kron(sx, s) for s in (sx, sy, sz)] +
                        [np.kron(sz, np.eye(2))])

    def operator(v):
        return np.einsum('i,ijk->jk', v, matrices)

    q = 2 * np.arcsin(omega / (2 * C))
    for k, nu in (([.17, -.28, .43], .11), ([-1.12, .61, -.22], -.63),
                  ([1.83, -2.1, .71], 1.82)):
        k = np.asarray(k)
        d = coefficients(k)
        h = operator(d)
        z = 1j * nu
        gplus = np.linalg.inv((z + omega) * eye - h)
        gminus = np.linalg.inv((z - omega) * eye - h)
        for sign in (-1, 1):
            shifted = k + np.array([0., 0., sign * q])
            dl = coefficients(shifted)
            gmiddle = np.linalg.inv(z * eye - operator(dl))
            denominator = ((z + omega)**2 - d @ d) * (z**2 - dl @ dl) * ((z - omega)**2 - d @ d)
            for i, j in ((0, 1), (1, 0), (0, 0), (1, 1)):
                direct = np.trace(gamma4 @ gplus @ operator(velocity(k, j)) @ gmiddle
                                  @ operator(velocity(k, i)) @ gminus)
                reduced = 2 * omega * oriented_trace(k, shifted, i, j) / denominator
                np.testing.assert_allclose(direct, reduced, rtol=2e-12, atol=1e-13)
        for i in (0, 1):
            contact = np.zeros(4)
            contact[i] = -T * np.sin(k[i])
            contact[3] = R * np.cos(k[i])
            assert abs(np.trace(gamma4 @ gplus @ operator(contact) @ gminus)) < 1e-13


def contour(omega, n_momentum, n_frequency, speed=C):
    q = 2 * np.arcsin(omega / (2 * speed))
    u, wu = leggauss(n_momentum)
    knots, weights = (u + 1) * np.pi / 2, wu / 2
    # x and y reflections leave the determinant and energies invariant.
    xy = np.stack(np.meshgrid(knots, knots, indexing="ij"), axis=-1)
    weight_xy = np.outer(weights, weights)
    # Explicitly include both z signs and the two separate photon orderings.
    k = np.empty((*xy.shape[:-1], 3))
    k[..., :2] = xy
    f, wf = leggauss(n_frequency)
    angle = (f + 1) * np.pi / 4
    nu = np.tan(angle)
    nu2 = nu**2
    weight_nu = wf * (1 + nu2) / 4  # even integral dnu/(2 pi)
    summed = np.zeros(2)
    for kz, wz in zip(np.r_[-knots, knots], np.tile(weights / 2, 2)):
        k[..., 2] = kz
        d = coefficients(k)
        e2 = np.sum(d*d, axis=-1)[..., None]
        paired = (omega**2 - nu2 - e2)**2 + 4 * omega**2 * nu2
        for a, (sign, i, j) in enumerate(((1, 0, 1), (-1, 1, 0))):
            shifted = k + np.array([0., 0., sign * q])
            dl = coefficients(shifted)
            el2 = np.sum(dl*dl, axis=-1)[..., None]
            frequency_integral = np.sum(weight_nu / ((-nu2 - el2) * paired), axis=-1)
            numerator = 2 * omega * oriented_trace(k, shifted, i, j)
            summed[a] += wz * np.sum(weight_xy * numerator * frequency_integral)
    np.testing.assert_allclose(summed[0], summed[1], rtol=1e-10)
    kernel = float(summed.sum())
    return {"per_order_xy": summed.tolist(), "K_xy": kernel,
            "K_xy_over_2omega_qhat": kernel / (2 * omega * 2 * np.sin(q / 2))}


def calculate():
    omega = POLE["omega"] / 2
    assert omega < MASS and omega < 2 * C
    direct_orbital_test(omega)
    comparisons = {f"{n}x{nf}": contour(omega, n, nf) for n, nf in ((14, 24), (24, 36), (36, 52))}
    at_pole = comparisons["36x52"]["K_xy"]
    np.testing.assert_allclose(at_pole, comparisons["24x36"]["K_xy"], rtol=3e-7)
    soft = contour(omega * .01, 30, 44)
    slow_photon = contour(omega, 36, 52, C / 2)
    static = read("../3269/results.json")["centered_profiles"]["circle"]["grid"]["64"]["charge_per_radian_at_zero"]
    theta_slope = static * 2 * np.pi / MASS
    coefficient = theta_slope / (4 * np.pi**2)
    np.testing.assert_allclose(soft["K_xy_over_2omega_qhat"], coefficient, rtol=6e-5)
    return {"pole_energy": POLE["omega"], "photon_frequency": omega,
            "photon_qz_positive": 2 * np.arcsin(omega / (2 * C)),
            "momentum_by_frequency_orders": comparisons, "soft_at_0.01_pole_frequency": soft,
            "same_pole_at_half_light_speed": slow_photon,
            "3269_static_theta_m5_slope": theta_slope,
            "amplitude_ratio_to_soft_prediction": comparisons["36x52"]["K_xy_over_2omega_qhat"] / coefficient,
            "signed_reduced_pole_vertex_per_sqrt_N": at_pole * np.sqrt(POLE["aux_one_quantum_weight_times_N"]),
            "direct_orbital_trace_and_same_axis_contact_checks": True}


def clean(x):
    if isinstance(x, dict):
        return {key: clean(value) for key, value in x.items()}
    if isinstance(x, list):
        return [clean(value) for value in x]
    return float(f"{x:.10g}") if isinstance(x, (float, np.floating)) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = clean(calculate())
    output = HERE / "independent_results.json"
    if args.check:
        assert data == read(output.name)
        primary = read("results.json")
        by_order = primary["K_xy_by_quadrature_order"]
        np.testing.assert_allclose(data["momentum_by_frequency_orders"]["36x52"]["K_xy"],
                                   by_order[max(by_order, key=int)], rtol=2e-7)
        print("3272 independent contour integral passed")
    else:
        output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
