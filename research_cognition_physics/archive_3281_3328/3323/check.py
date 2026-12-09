"""One-loop, on-shell scalar-photon vertex and its recoiling material target."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent


def quadrature(order, end=1.0):
    nodes, weights = leggauss(order)
    return (nodes + 1) * (end / 2), weights * (end / 2)


def triangle_measure(order):
    x, w = quadrature(order)
    xy = x[:, None] * ((1 - x[:, None]) * x[None, :])
    measure = 3 * np.outer(w * (1 - x), w) * (1 - 4 * xy)
    assert np.all(measure > 0) and abs(measure.sum() - 1) < 3e-14
    return xy, measure


def form(tau):
    if tau == 0:
        return 1.0
    if tau < 0:
        f = -math.asinh(math.sqrt(-tau)) ** 2
    elif tau <= 1:
        f = math.asin(math.sqrt(tau)) ** 2
    else:
        beta = math.sqrt(1 - 1 / tau)
        f = -(2 * math.atanh(beta) - 1j * math.pi) ** 2 / 4
    return 1.5 * (tau + (tau - 1) * f) / tau**2


def dispersion(X):
    h, w = quadrature(96, 21)
    beta = np.tanh(h)
    inv_cosh_sq = np.cosh(h) ** -2
    return w @ (3 * beta**3 * h * inv_cosh_sq / (1 + X * inv_cosh_sq))


def dot(a, b):
    return a[0] * b[0] - a[1:] @ b[1:]


def in_plane_vertex(k, p, e, f):
    return dot(k, p) * dot(e, f) - dot(k, f) * dot(p, e)


def scattering(c, source, photon, mass):
    target, omega = c["vacuum_a"], c["incident_energy"]
    xy, measure = triangle_measure(48)
    rows, xs, forms = [], [], []
    for degrees in c["angles_degrees"]:
        angle = math.radians(degrees)
        cosine, sine = math.cos(angle), math.sin(angle)
        scattered = omega / (1 + omega / target * (1 - cosine))
        k = omega * np.array([1, 0, 0, 1])
        p = scattered * np.array([1, sine, 0, cosine])
        q = k - p
        rest = np.array([target, 0, 0, 0])
        assert math.isclose(dot(rest + q, rest + q), target**2, abs_tol=3e-15)
        t = dot(q, q)
        X = -t / (4 * mass**2)
        h = form(-X)
        assert abs(h - np.sum(measure / (1 + 4 * xy * X))) < 5e-14
        assert abs(h - dispersion(X)) < 7e-14
        ei = np.array([[0, 1, 0, 0], [0, 0, 1, 0]])
        ef = np.array([[0, cosine, 0, -sine], [0, 0, 1, 0]])
        jones = np.array([[in_plane_vertex(k, p, a, b) for a in ei] for b in ef])
        assert np.allclose(jones, np.diag([-t/2, t/2]), atol=1e-15)
        assert max(abs(in_plane_vertex(k, p, k, b)) for b in ef) < 1e-15
        assert max(abs(in_plane_vertex(k, p, a, p)) for a in ei) < 1e-15
        matrix = jones * (source * photon * h / t)
        circ = np.array([[1, 1], [1j, -1j]]) / math.sqrt(2)
        helicity = circ.conj().T @ matrix @ circ
        assert np.max(abs(np.diag(helicity))) < 1e-16
        cross = (scattered / omega)**2 * abs(helicity[1, 0])**2 / (64 * math.pi**2 * target**2)
        rows.append({"angle": degrees, "omega_out": scattered, "minus_t": -t,
                     "H": h, "amplitude_parallel": matrix[0, 0], "amplitude_perp": matrix[1, 1],
                     "flip_dsigma_lab_dOmega": cross})
        xs.append(X)
        forms.append(h)
    for row in rows:
        row["cross_over_first_angle"] = row["flip_dsigma_lab_dOmega"] / rows[0]["flip_dsigma_lab_dOmega"]
    def curvature(x, y):
        return np.diff(np.diff(y) / np.diff(x)) / (x[2:] - x[:-2])
    xs, forms = np.array(xs), np.array(forms)
    curved = curvature(xs, forms)
    np.testing.assert_allclose(curved, curvature(xs, forms + 0.24 - 0.61 * xs), atol=8e-14)
    integral = [np.sum(measure * (4 * xy)**2 / np.prod(1 + 4 * xy[..., None] * xs[i:i+3], axis=2))
                for i in range(2)]
    np.testing.assert_allclose(curved, integral, rtol=1e-12)
    return rows, {"second_divided_differences_in_X": curved.tolist(), "window_ratio": curved[1] / curved[0]}


def bessel_remainder(z, order):
    u, w = quadrature(order, 6)
    value = np.zeros_like(z, dtype=float)
    for t, weight in zip(u, w):
        value += weight * np.exp(-z * math.cosh(t)) * math.cosh(2 * t)
    return z**2 * value / 2


def impact_rows(c, source, photon, mass, order):
    xy, measure = triangle_measure(order)
    target, omega = c["vacuum_a"], c["incident_energy"]
    amplitude = -source * photon / 2
    rows = []
    for b in c["impact_parameters"]:
        correction = np.sum(measure * bessel_remainder(mass * b / np.sqrt(xy), order))
        bound = bessel_remainder(2 * mass * b, order)
        assert 0 < correction < bound < 1
        tangent = amplitude * (1 - correction) / (4 * target * omega * math.pi * b**2)
        rows.append({"b": b, "threshold_remainder": correction, "remainder_upper": float(bound),
                     "phase_radial": -tangent, "phase_tangential": tangent})
    return rows


def evaluate(c):
    m = c["charged_Dirac_mass_over_a"] * c["vacuum_a"]
    f = math.sqrt(c["scale_kinetic_Z"]) * c["vacuum_a"]
    source = 2 * c["vacuum_a"]**2 / f
    photon = 2 * c["electric_charge_units"]**2 / (3 * math.pi * c["inverse_alpha"] * f)
    rows, differences = scattering(c, source, photon, m)
    timelike = []
    for tau in c["timelike_s_over_4m2"]:
        h = complex(form(tau))
        timelike.append({"s_over_4m2": tau, "Re_H": h.real, "Im_H": h.imag})
    impacts = impact_rows(c, source, photon, m, 64)
    coarse = impact_rows(c, source, photon, m, 48)
    for new, old in zip(impacts, coarse):
        np.testing.assert_allclose(list(new.values()), list(old.values()), rtol=2e-8, atol=2e-14)
    return {"mass": m, "f": f, "source_vertex": source, "h_gamma_gamma_coupling_zero": photon,
            "soft_parallel_amplitude": -source * photon / 2, "real_photon_scalar_pole_residue": 0,
            "timelike_form": timelike, "lab_scattering": rows, "affine_contact_filter": differences,
            "paraxial_impact_phases": impacts}


def check(saved, fresh):
    if isinstance(fresh, dict):
        assert fresh.keys() == saved.keys()
        for key in fresh:
            check(saved[key], fresh[key])
    elif isinstance(fresh, list):
        assert len(fresh) == len(saved)
        for a, b in zip(saved, fresh):
            check(a, b)
    else:
        assert math.isclose(saved, fresh, abs_tol=1e-20, rel_tol=8e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    answer = evaluate(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    path = HERE / "results.json"
    if args.check:
        check(json.loads(path.read_text(encoding="utf-8")), answer)
        print("3323 checked")
    else:
        path.write_text(json.dumps(answer, indent=2, allow_nan=False) + "\n", encoding="utf-8")
