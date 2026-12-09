"""Uniform bound pole -> two continuum photons of a cubic link Maxwell field."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent


def read(relative):
    return json.loads((HERE / relative).read_text(encoding="utf-8"))


CFG = read("inputs.json")
BAND = read(CFG["band_inputs"])
T, R = read(CFG["band_fit"])["calibrated_hopping_and_wilson"]
M = BAND["mass_rest_gap_half"]
C = BAND["photon_speed"]
LAMBDA = BAND["field_charge_squared_times_electric_stiffness"]
POLE = read(CFG["neutral_pole"])["integration_orders"]["48"]["qz_in_pi"]["0.0"]
ENERGY = POLE["omega"]
W = ENERGY / 2
H = W / C
WEIGHT = POLE["aux_one_quantum_weight_times_N"]


def quadrature(n, lower, upper):
    x, w = leggauss(n)
    return (lower + upper) / 2 + (upper - lower) * x / 2, w * (upper - lower) / 2


class MaterialGrid:
    def __init__(self, n):
        axis = np.arange(n) * (2 * np.pi / n)
        self.k = np.meshgrid(axis, axis, axis, indexing="ij", sparse=True)
        self.s = [np.sin(ki) for ki in self.k]
        self.mass = M + R * sum(1 - np.cos(ki) for ki in self.k)
        energy = np.sqrt(self.mass**2 + T**2 * sum(s*s for s in self.s))
        self.a = energy - W
        self.b = energy + W
        self.common = 2 * self.a * self.b * (self.a + self.b)

    def kernel(self, direction, radius=H):
        q = 2 * np.arcsin(radius * direction / 2)
        mid = [k + qi / 2 for k, qi in zip(self.k, q)]
        shifted = [k + qi for k, qi in zip(self.k, q)]
        cos_mid = [np.cos(p) for p in mid]
        mass_l = M + R * sum(1 - np.cos(p) for p in shifted)
        e_l = np.sqrt(mass_l**2 + T**2 * sum(np.sin(p)**2 for p in shifted))
        # Determinant of the three midpoint currents and d(k) in (1,2,3,5).
        det = self.mass * cos_mid[0] * cos_mid[1] * cos_mid[2]
        for i in range(3):
            det -= R * self.s[i] * np.sin(mid[i]) * cos_mid[(i+1) % 3] * cos_mid[(i+2) % 3]
        integrated = (self.a + self.b + e_l) / (self.common * e_l * (self.a + e_l) * (self.b + e_l))
        return 16 * W * radius * T**3 * float(np.mean(det * integrated))


def direction(mu, phi):
    transverse = np.sqrt(1 - mu**2)
    return np.array([transverse*np.cos(phi), transverse*np.sin(phi), mu])


def jacobian(n, radius=H):
    return np.prod(1 - (radius*n/2)**2)**(-.5)


def cone_edge(phi):
    # Physical direction of the ray is the group velocity, not qhat itself.
    cos_angle = np.cos(np.deg2rad(CFG["cone_half_angle_degrees"]))
    lo, hi = 0., 1.
    for _ in range(48):
        mu = (lo + hi) / 2
        n = direction(mu, phi)
        ray = n * np.sqrt(1 - (H*n/2)**2)
        if ray[2] < cos_angle * np.linalg.norm(ray):
            lo = mu
        else:
            hi = mu
    return (lo + hi) / 2


def shell(n, beta):
    if beta == 0:
        return H, 1.
    nx, ny, nz = n
    f = beta * ((nx*ny)**2 + (ny*nz)**2 + (nz*nx)**2)
    lo, hi = 0., H
    for _ in range(48):
        radius = (lo + hi) / 2
        if radius**2 * (1 + f*radius**4) < H**2:
            lo = radius
        else:
            hi = radius
    radius = (lo + hi) / 2
    shift = f * radius**4
    radial_weight = (radius/H)**2 * np.sqrt(1 + shift) / (1 + 3*shift)
    return radius, radial_weight


def angular_integrals(grid, order, cone=False, beta=0.):
    # All sign reflections plus x/y interchange; full-sphere mean.
    phis, weights_phi = quadrature(order, 0, np.pi/4)
    total, geometry = 0., 0.
    for phi, wp in zip(phis, weights_phi):
        mus, weights_mu = quadrature(order, cone_edge(phi) if cone else 0., 1.)
        for mu, wm in zip(mus, weights_mu):
            n = direction(mu, phi)
            radius, radial_weight = shell(n, beta)
            weighted_j = (4 / np.pi) * wp * wm * jacobian(n, radius) * radial_weight
            total += weighted_j * grid.kernel(n, radius)**2
            geometry += weighted_j
    return total, geometry


def box_geometry(side, duration):
    # Gaussian energy filter, all signed momenta. Limit work outside 8 widths.
    maximum = 2 * np.arcsin((ENERGY + 8 / duration) / (4 * C))
    limit = int(np.floor(side * maximum / (2*np.pi)))
    idx = np.arange(limit + 1)
    h2 = (2 * np.sin(np.pi * idx / side))**2
    g = np.where(idx == 0, 1, 2)
    h2_xy = h2[:, None] + h2[None, :]
    g_xy = g[:, None] * g[None, :]
    total = 0.
    for zi in idx:
        detuning = (2 * C * np.sqrt(h2_xy + h2[zi]) - ENERGY) * duration
        total += g[zi] * np.sum(g_xy * np.exp(-detuning**2))
    return total * duration / (np.sqrt(np.pi) * side**3)


def calculate():
    assert W < M and H < 2
    convergence = {}
    grid = None
    last_order = None
    for n, angular in CFG["momentum_and_angular_orders"]:
        if n != last_order:
            grid = MaterialGrid(n)
            last_order = n
        total, geometry = angular_integrals(grid, angular)
        coefficient = WEIGHT * total / (8 * np.pi * C**3)
        convergence[f"{n}x{angular}"] = coefficient
    np.testing.assert_allclose(convergence["80x5"], coefficient, rtol=1e-6)
    np.testing.assert_allclose(convergence["64x3"], convergence["80x3"], rtol=3e-6)
    heldout = {}
    for name, v in (("axis", [0, 0, 1]), ("face_diagonal", [1, 1, 0]),
                    ("body_diagonal", [1, 1, 1]), ("general_123", [1, 2, 3])):
        n = np.asarray(v) / np.linalg.norm(v)
        kernel = grid.kernel(n)
        heldout[name] = {"K": kernel, "relative_angular_intensity": jacobian(n) * kernel**2 / total}
    axial = read(CFG["axial_holdout"])
    axis_k = axial["K_xy_by_quadrature_order"]
    np.testing.assert_allclose(heldout["axis"]["K"], axis_k[max(axis_k, key=int)], rtol=1e-6)
    cone, _ = angular_integrals(grid, 5, cone=True)
    crosscheck_cone, _ = angular_integrals(grid, 3, cone=True)
    np.testing.assert_allclose(crosscheck_cone, cone, rtol=2e-6)
    beta = CFG["additional_magnetic_mixed_difference_strength"]
    altered, _ = angular_integrals(grid, 7, beta=beta)
    altered_coarse, _ = angular_integrals(grid, 5, beta=beta)
    np.testing.assert_allclose(altered, altered_coarse, rtol=2e-5)
    dos = H**2 * geometry / (4 * np.pi**2 * C)
    box = {str(t): {str(l): box_geometry(l, t) / dos for l in CFG["finite_box_sides"]}
           for t in CFG["gaussian_time_windows"]}
    width = coefficient * LAMBDA**2
    k_soft = 2 * W * H * axial["soft_limit_theta_prime_m5_over_4pi2"]
    return {"omega_pole": ENERGY, "photon_frequency": W, "qhat_radius": H,
            "N_times_y_weight": WEIGHT, "field_lambda": LAMBDA,
            "width_over_N_lambda_squared_by_momentum_and_angular_order": convergence,
            "width_over_N_lambda_squared": coefficient, "width_over_N": width,
            "N_times_inverse_partial_width": 1 / width,
            "width_over_N_over_pole_energy": width / ENERGY,
            "angular_means": {"J": geometry, "J_K_squared": total},
            "angular_checks": heldout, "two_group_velocity_cones_fraction": cone / total,
            "same_axial_dispersion_modified_photon_width_ratio": altered / total,
            "width_over_soft_vertex_width_same_lattice_shell": total / (geometry*k_soft**2),
            "oriented_pair_dos_per_cell": dos, "gaussian_box_dos_over_sharp_bulk": box}


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    return float(f"{value:.10g}") if isinstance(value, (float, np.floating)) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = clean(calculate())
    if args.check:
        assert data == read("results.json")
        print("3275 continuum photon shell check passed")
    else:
        (HERE / "results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
