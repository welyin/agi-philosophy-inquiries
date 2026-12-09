"""Full interacting plaquette-plus-rotors transfer, pole dispersion and CP-PACS data."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).parent


def symmetry_orbits(order):
    shape = (order,) * 4
    groups = []
    visited = set()
    for item in itertools.product(range(order), repeat=4):
        if item in visited:
            continue
        orbit = set()
        for permutation in (item, item[::-1]):
            for offset in range(4):
                rotated = permutation[offset:] + permutation[:offset]
                orbit.add(rotated)
                orbit.add(tuple(-x % order for x in rotated))
        visited.update(orbit)
        groups.append(sorted(np.ravel_multi_index(tuple(zip(*orbit)), shape)))
    return groups


def square(config, order):
    shape = (order,) * 4
    theta = 2 * np.pi * np.arange(order) / order
    grid = np.indices(shape)
    plaquette = np.cos(theta[np.sum(grid, axis=0) % order]).ravel()
    matter_links = np.mean(np.cos(theta[grid]), axis=0).ravel()
    side = np.exp((4 * config["kappa"] * matter_links + config["beta"] * plaquette) / 2.)
    multiplier = np.ones(shape)
    # Fourier coefficients of positive one-link transfer kernels.
    gauge_weight = np.fft.fft(np.exp(config["beta"] * np.cos(theta))).real
    charge_weight = np.fft.fft(np.exp(config["kappa"] * np.cos(theta))).real
    gauge_weight /= gauge_weight[0]
    charge_weight /= charge_weight[0]
    for edge in range(4):
        multiplier *= gauge_weight[grid[edge]] * charge_weight[(grid[edge] - grid[edge-1]) % order]
    assert multiplier.min() > 0.
    groups = symmetry_orbits(order)
    rep = np.array([g[0] for g in groups])
    scale = np.sqrt([len(g) for g in groups])
    transfer = np.empty((len(groups), len(groups)))
    for j, group in enumerate(groups):
        state = np.zeros(order ** 4)
        state[group] = side[group] / scale[j]
        evolved = np.fft.ifftn(multiplier * np.fft.fftn(state.reshape(shape))).real.ravel()
        transfer[:, j] = scale * side[rep] * evolved[rep]
    assert np.max(np.abs(transfer - transfer.T)) < 2e-12
    eigenvalues, vectors = np.linalg.eigh((transfer + transfer.T) / 2.)
    ratio = eigenvalues / eigenvalues[-1]
    vacuum = vectors[:, -1]
    mat = vectors.T @ (matter_links[rep] * vacuum)
    flux = vectors.T @ (plaquette[rep] * vacuum)
    # Remove the disconnected vacuum; bound all numerically small positive modes.
    mat[-1], flux[-1] = 0., 0.
    keep = ratio >= config["retained_eigenvalue_ratio"]
    energies = -np.log(ratio[keep])
    response = 2 * np.sum(mat[keep] * flux[keep] * np.sin(config["real_time"] * energies))
    tail = 2 * np.linalg.norm(flux[~keep]) * np.linalg.norm(mat[~keep])
    direct_euclidean = ((plaquette[rep] * vacuum) @ transfer @ (matter_links[rep] * vacuum)
                        / eigenvalues[-1] - np.dot(vacuum ** 2, plaquette[rep]) *
                        np.dot(vacuum ** 2, matter_links[rep]))
    euclidean = np.dot(mat * flux, ratio)
    assert abs(direct_euclidean - euclidean) < 2e-13
    assert tail < 1e-8
    return {"Z_order": order, "physical_basis": order ** 4, "even_invariant_basis": len(groups),
            "flux_mean": np.dot(vacuum ** 2, plaquette[rep]), "dressed_matter_hop_mean":
            np.dot(vacuum ** 2, matter_links[rep]), "connected_mixed_one_step": euclidean,
            "real_time_flux_response_to_matter_kick": response,
            "dropped_cross_response_abs_bound_under_1e_minus8": bool(tail < 1e-8)}


def free_pole(M, length, axes):
    p_component = length / math.sqrt(axes)
    spatial = axes * (2 * math.sin(p_component / 2)) ** 2
    E = 2 * math.asinh(math.sqrt((2 * math.sinh(M / 2)) ** 2 + spatial) / 2)
    return {"rest_energy_a": M, "occupied_spatial_axes": axes, "energy_a": E,
            "finite_dispersion_slope": (E ** 2 - M ** 2) / length ** 2}


def calculate(data):
    cfg = data["square_rotor"]
    assert cfg["imaginary_step"] == 1
    simulations = [square(cfg, order) for order in cfg["cyclic_group_orders"]]
    mass, length = data["gaussian"]["rest_mass_a"], data["gaussian"]["momentum_a"]
    calibration = data["cp_pacs"]
    fps, fv = calibration["fermion_calibration_PS"], calibration["fermion_calibration_V"]
    gps, gv = calibration["gauge_calibration_PS"], calibration["gauge_calibration_V"]
    bracket = [(fps[0] - fps[1]) / (fv[0] + fv[1]) - 1,
               (fps[0] + fps[1]) / (fv[0] - fv[1]) - 1]
    xi = calibration["renormalized_fermion_xi"]
    two_central = sum(val / err ** 2 for val, err in xi[:2]) / sum(1 / err ** 2 for _, err in xi[:2])
    two_err = 1 / math.sqrt(sum(1 / err ** 2 for _, err in xi[:2]))
    return {"interacting_finite_groups": simulations, "finite_free_model": [
        free_pole(M, length, axes) for M in (0., mass) for axes in (1, 3)],
        "p_to_zero_matter_effective_c_squared": mass / math.sinh(mass),
        "cp_pacs_reanalysis": {"PS_over_V_bare_fermion_minus_1": fps[0] / fv[0] - 1,
            "fermion_ratio_box_all_reported_widths": bracket,
            "PS_over_V_bare_gauge_minus_1": gps[0] / gv[0] - 1,
            "weighted_8_10_predict_12_if_no_volume_shift": two_central,
            "uncertainty_assuming_independent_ensembles": two_err, "observed_on_12": xi[2][0],
            "standardized_difference_assuming_independence":
            (two_central - xi[2][0]) / math.hypot(two_err, xi[2][1])}}


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return float(format(value, ".9g")) if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(calculate(json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))))
    target = ROOT / "results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == result
        print("3112 positive matter-gauge transfer, finite pole and lattice calibration verified")
    else:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

