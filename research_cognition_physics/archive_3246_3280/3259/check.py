"""Gauge-linked four-site matter: static calibration and on-shell two-polarization test."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent


def axial_kernel_difference(n, start, end):
    """G(start)-G(end) on a periodic cubic unit lattice, exact Fourier sum."""
    sine = np.sin(np.pi * np.arange(n) / n)**2
    gamma = np.arccosh(1 + 2 * (sine[:, None] + sine[None, :]))
    gamma[0, 0] = 1
    denominator = 2 * np.sinh(gamma) * (-np.expm1(-gamma * n))

    def images(distance):
        return np.exp(-gamma * distance) + np.exp(-gamma * (n - distance))

    difference = (images(start) - images(end)) / denominator
    difference[0, 0] = (end * (n - end) - start * (n - start)) / (2*n)
    return float(difference.mean())


def assert_green_identity():
    n = 12
    indices = np.arange(n)
    part = 4 * np.sin(np.pi * indices / n)**2
    lap = part[:, None, None] + part[None, :, None] + part[None, None, :]
    lap[0, 0, 0] = 1
    difference = np.cos(2 * np.pi * indices * 2/n) - np.cos(2 * np.pi * indices * 5/n)
    np.testing.assert_allclose((difference[None, None, :] / lap).mean(),
                               axial_kernel_difference(n, 2, 5), atol=1e-14)


def assert_local_gauss(embedding, spacing):
    # At every fine node the oriented string carries exactly the end charge difference.
    for length in [*embedding, *(1 - embedding), 1.0]:
        links = int(round(length / spacing))
        assert abs(links * spacing - length) < 1e-12
        incidence = np.eye(links+1)[:, 1:] - np.eye(links+1)[:, :-1]
        transfer = np.zeros(links+1)
        transfer[0], transfer[-1] = -1, 1
        np.testing.assert_array_equal(incidence @ np.ones(links), transfer)


def axis_operators(u, v, d):
    # At zero transverse crystal momentum, both bond paths connect the two orbitals.
    lower = np.array([[0., 0.], [1., 0.]])
    uniform = lower + lower.T
    h = -(u + v) * uniform
    current = -1j*(u*d-v*(1-d))*(lower-lower.T)
    contact = (u*d*d+v*(1-d)**2)*uniform
    return h, current, contact


def fock_backscatter(u, v, d, z_hop, q, omega):
    """Independent 60-dimensional matter × photon check. External leg factors omitted."""
    configurations = [s for s in product(range(3), repeat=4) if sum(s) <= 2]
    index = {row: i for i, row in enumerate(configurations)}
    signs = np.array([1, 1, -1, -1])
    basis_size = len(configurations)
    annihilation = []
    for mode in range(4):
        ladder = np.zeros((basis_size, basis_size))
        for j, row in enumerate(configurations):
            if row[mode]:
                lowered = list(row)
                lowered[mode] -= 1
                ladder[index[tuple(lowered)], j] = np.sqrt(row[mode])
        annihilation.append(ladder)
    x_ops = []
    for axis in range(2):
        down = annihilation[axis] + annihilation[axis+2]
        x_ops.append(down + down.T)
    local = [axis_operators(*params) for params in zip(u, v, d)]
    hx, jx, dx = [np.kron(op, np.eye(2)) for op in local[0]]
    hy, jy, dy = [np.kron(np.eye(2), op) for op in local[1]]
    material_h = hx + hy
    ground_energy, bands = np.linalg.eigh(material_h)
    ground = bands[:, 0]
    linear = np.kron(x_ops[0], jx) + np.kron(x_ops[1], jy)
    quadratic = (np.kron(x_ops[0] @ x_ops[0], dx) + np.kron(x_ops[1] @ x_ops[1], dy))/2
    initial_energy = ground_energy[0] - 2*z_hop*np.cos(q) + omega
    resolvent = np.zeros_like(linear)
    for i, row in enumerate(configurations):
        if sum(row) == 1:
            continue
        pz = -q * (signs @ row)
        intermediate = ground_energy - 2*z_hop*np.cos(pz) + omega*sum(row)
        denominator = initial_energy - intermediate
        assert np.min(np.abs(denominator)) > 1e-8
        sl = slice(4*i, 4*i+4)
        resolvent[sl, sl] = (bands / denominator) @ bands.T
    kernel = quadratic + linear @ resolvent @ linear
    single = np.eye(4, dtype=int)
    blocks = [slice(4*index[tuple(s)], 4*index[tuple(s)]+4) for s in single]
    return np.array([[np.real(ground @ kernel[blocks[o+2], blocks[i]] @ ground)
                      for i in range(2)] for o in range(2)])


def rounded(x):
    if isinstance(x, dict):
        return {key: rounded(value) for key, value in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [rounded(value) for value in x]
    return round(float(x), 13)


def calculate(params):
    assert_green_identity()
    length, a = params["length_in_unit_cells"], params["fine_grid_spacing"]
    electric, magnetic = params["field_electric"], params["field_magnetic"]
    n = round(length/a)
    start, end = [round(x/a) for x in params["static_calibration_distances"]]
    extra = round(params["holdout_static_distance"]/a)
    kernel = axial_kernel_difference(n, start, end)/a
    work = params["synthetic_charge_squared_for_calibration_only"]*electric*kernel
    charge_strength = work/kernel
    u, v = np.array(params["intracell_hop_xy"]), np.array(params["intercell_hop_xy"])
    z_hop = params["hop_z"]
    mass_inv = u*v/(u+v)
    # Zero-field band curvature checked against an independent finite difference.
    dk = 2e-4
    for idx in range(2):
        eig = lambda k: -abs(u[idx]+v[idx]*np.exp(1j*k))
        np.testing.assert_allclose(2*(eig(dk)-eig(0))/dk**2, mass_inv[idx], atol=2e-8)
    data = {"pinned_source": {"calibration_energy": work, "inferred_g2_times_electric": charge_strength,
                              "holdout_extra_separation_work": charge_strength * axial_kernel_difference(n, end, extra)/a},
            "inverse_mass_xyz": [*mass_inv, 2*z_hop], "field_speed": np.sqrt(electric*magnetic)}
    for name in ("main", "alternate"):
        d = np.array(params[f"{name}_internal_lengths_xy"])
        assert_local_gauss(d, a)
        contact = u*d**2 + v*(1-d)**2
        current = u*d - v*(1-d)
        np.testing.assert_allclose(contact-current**2/(u+v), mass_inv)
        rows = {}
        for j in params["positive_wave_numbers"]:
            q = 2*np.pi*j/length
            omega = 2*np.sqrt(electric*magnetic)/a*np.sin(q*a/2)
            recoil = 2*z_hop*(1-np.cos(q))
            gaps = 2*(u+v)-recoil
            assert min(gaps) > omega
            k = contact-2*current**2*gaps/(gaps**2-omega**2)
            np.testing.assert_allclose(fock_backscatter(u, v, d, z_hop, q, omega), np.diag(k), atol=2e-12)
            crossed = (k[0]-k[1])**2/(2*(k @ k))
            rows[str(j)] = {"q": q, "omega": omega, "virtual_gaps": gaps, "recoil": recoil,
                            "amplitude_reduced_xy": k, "amplitude_times_2omegaV_xy": charge_strength*k,
                            "crossed_fraction_45deg_given_backscatter": crossed}
        data[name] = {"contact": contact, "static_virtual_subtraction": current**2/(u+v), "modes": rows}
        last = np.asarray(rows[str(max(params["positive_wave_numbers"]))]["amplitude_reduced_xy"])
        parallel, crossed = abs(sum(last))/2, abs(last[0]-last[1])/2
        tolerance = 0.05
        lower = max(0., crossed-tolerance)**2
        upper = (crossed+tolerance)**2
        data[name]["crossed_fraction_with_0p05_operator_error"] = [
            lower/(lower+(parallel+tolerance)**2),
            upper/(upper+max(0., parallel-tolerance)**2),
        ]
    return rounded(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    output = calculate(json.loads((BASE/"inputs.json").read_text(encoding="utf-8")))
    file = BASE/"results.json"
    if opts.check:
        assert json.loads(file.read_text(encoding="utf-8")) == output
        print("3259 main OK")
    else:
        file.write_text(json.dumps(output, indent=2)+"\n", encoding="utf-8")
