"""Thermal slab, tested by separate real-space matrices and mode calorimetry."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent


def cyclic_laplacian(sites):
    incidence = np.eye(sites) - np.roll(np.eye(sites), 1, axis=1)
    return incidence.T @ incidence


def transverse_eigenvalues(nx, ny, x, y, c):
    ax = (2 * c * nx / x * np.sin(np.pi * np.arange(nx) / nx)) ** 2
    ay = (2 * c * ny / y * np.sin(np.pi * np.arange(ny) / ny)) ** 2
    return ax, ay


def thermal(e, temperature, d_normal, d_x):
    z = e / temperature
    occ = 1 / np.expm1(z)
    f = temperature * np.log(-np.expm1(-z))
    return np.array([
        np.sum(f),
        np.sum(occ * e / temperature - f / temperature),
        np.sum(z**2 * occ * (1 + occ)),
        -np.sum(occ * d_normal),
        -np.sum(occ * d_x),
    ])


def modal(par, lengths, temperature, bc):
    nx, ny = par["lateral_sites"]
    m = par["normal_neumann_sites"]
    x, y, length = lengths
    gap, c = par["gap"], par["speed"]
    ax, ay = transverse_eigenvalues(nx, ny, x, y, c)
    indices = {"D": np.arange(1, m), "N": np.arange(m), "zero": [0]}[bc]
    az = (2 * c * m / length * np.sin(np.pi * np.asarray(indices) / (2 * m)))**2
    e = np.sqrt(gap**2 + ax[:, None, None] + ay[None, :, None] + az)
    return thermal(e, temperature, -az / (length * e), -ax[:, None, None] / (x * e))


def matrix_free_energy(par, lengths, temperature, bc):
    nx, ny = par["lateral_sites"]
    m = par["normal_neumann_sites"]
    x, y, length = lengths
    gap, c = par["gap"], par["speed"]
    incidence = np.diff(np.eye(m), axis=0)
    normal = incidence.T @ incidence if bc == "N" else incidence @ incidence.T
    lateral = (c * nx / x)**2 * np.kron(cyclic_laplacian(nx), np.eye(ny))
    lateral += (c * ny / y)**2 * np.kron(np.eye(nx), cyclic_laplacian(ny))
    total = np.kron(lateral, np.eye(normal.shape[0]))
    total += (c * m / length)**2 * np.kron(np.eye(nx * ny), normal)
    e = np.sqrt(gap**2 + np.linalg.eigvalsh(total))
    return temperature * np.log(-np.expm1(-e / temperature)).sum()


def continuum(gap, c, t):
    a = gap / t
    m = np.arange(1, 170, dtype=float)
    series = np.sum(np.exp(-m * a) * (a*a/m + 3*a/m**2 + 3/m**3))
    pts, w = np.polynomial.legendre.leggauss(90)
    z = a + (pts + 1) * 25
    quad = np.sum(w * 25 * z * (z/np.expm1(z) - np.log(-np.expm1(-z))))
    np.testing.assert_allclose(series, quad, rtol=2e-12)
    return t*t * series / (2*np.pi*c*c)


def tidy(value):
    return float(np.round(value, 9))


def run(par):
    dims = np.asarray(par["lengths"], dtype=float)
    d_end = dims.copy()
    d_end[2] = par["normal_end"]
    x_end = dims.copy()
    x_end[0] = par["lateral_x_end"]
    rows = []
    for t in par["temperatures"]:
        diff = lambda pos, temp: modal(par, pos, temp, "N") - modal(par, pos, temp, "D")
        delta = diff(dims, t)
        np.testing.assert_allclose(delta, modal(par, dims, t, "zero"), atol=1e-12)
        np.testing.assert_allclose(diff(d_end, t), delta, atol=2e-12)
        for bc in ["D", "N"]:
            np.testing.assert_allclose(matrix_free_energy(par, dims, t, bc),
                                       modal(par, dims, t, bc)[0], atol=1e-11)
        assert delta[1] > 0 and delta[2] > 0 and delta[4] > 0
        # Independent measurements of heat and transverse force for one x-stroke.
        h = 2e-5
        pts, weights = np.polynomial.legendre.leggauss(16)
        midpoint = (dims + x_end) / 2
        half = (x_end - dims) / 2
        force_slope_integral = 0.0
        for p, w in zip(pts, weights):
            at = midpoint + p * half
            force_slope = (diff(at, t + h)[4] - diff(at, t - h)[4]) / (2*h)
            force_slope_integral += t * w * half[0] * force_slope
        heat = t * (diff(x_end, t)[1] - delta[1])
        np.testing.assert_allclose(force_slope_integral, heat, atol=2e-9)
        assert heat > 0
        rows.append({"T": t, "delta_S": tidy(delta[1]), "delta_C": tidy(delta[2]),
                     "delta_normal_force": 0.0, "delta_lateral_force": tidy(delta[4]),
                     "delta_heat_x_stroke": tidy(heat)})

    area_rows = []
    for n in par["lattice_limit_lengths"]:
        ax, ay = transverse_eigenvalues(n, n, n, n, par["speed"])
        e = np.sqrt(par["gap"]**2 + ax[:, None] + ay)
        rho = thermal(e, 0.89, 0, 0)[1] / n**2
        area_rows.append({"sites_per_side": n, "lattice_S_per_area": tidy(rho)})
    assert abs(area_rows[-1]["lattice_S_per_area"] - area_rows[-2]["lattice_S_per_area"]) < 2e-8
    densities = [{"T": t, "continuum_S_per_area": tidy(continuum(par["gap"], par["speed"], t))}
                 for t in par["continuum_density_temperatures"]]
    return {"checks": "PASS", "difference": "Neumann minus Dirichlet",
            "finite_slab": rows, "fixed_spacing_area_limit": area_rows,
            "continuum_area_limit": densities}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((BASE / "inputs.json").read_text(encoding="utf-8")))
    blob = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    output = BASE / "results.json"
    if args.check:
        assert output.read_bytes() == blob
    else:
        with output.open("xb") as file:
            file.write(blob)
    print("2757 verified", hashlib.sha256(blob).hexdigest()[:12])
