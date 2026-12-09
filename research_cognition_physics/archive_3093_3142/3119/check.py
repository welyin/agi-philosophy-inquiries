"""Balanced bow-tie lattice. Ground-band hopping and strain at fixed reduced momentum."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def make_basis(cut):
    pairs = np.array([(i, j) for i in range(-cut, cut + 1) for j in range(-cut, cut + 1)])
    shifts = pairs[:, None, :] - pairs[None, :, :]
    cos2 = np.where(shifts == 0, 0.5, np.where(abs(shifts) == 1, 0.25, 0.0))
    bowtie = -np.prod(cos2, axis=2)
    diagonal = -0.5 * np.all(shifts == 0, axis=2) - 0.25 * (
        (abs(shifts[:, :, 0]) == 1) & (shifts[:, :, 0] == -shifts[:, :, 1])
    )
    return pairs, bowtie, diagonal


def spectrum(basis, periods_nm, recoil_length_nm, depths, sample_count, with_response=False):
    pairs, bowtie, diagonal = basis
    # Matrix eigenvalues are in the *original*, fixed (752 nm, Rb-87) units.
    # Potential is fixed when periods change. Changing mass maps to both lengths.
    potential = depths[0] * bowtie + depths[1] * diagonal
    q = (np.arange(sample_count) + 0.5) / sample_count - 0.5
    energies = np.empty((sample_count, sample_count))
    log_scale_slopes = np.empty_like(energies)
    log_depth_slopes = np.empty_like(energies)

    def hamiltonian(qx, qy):
        kinetic = np.sum((2 * (pairs + (qx, qy)) * recoil_length_nm / periods_nm) ** 2, axis=1)
        return kinetic, np.diag(kinetic) + potential

    def state(qx, qy):
        kinetic, matrix = hamiltonian(qx, qy)
        values, vectors = np.linalg.eigh(matrix)
        ground = vectors[:, 0]
        return values[0], -2 * np.dot(ground**2, kinetic), np.dot(ground, potential @ ground)

    for i, qx in enumerate(q):
        for j, qy in enumerate(q):
            if with_response:
                energies[i, j], log_scale_slopes[i, j], log_depth_slopes[i, j] = state(qx, qy)
            else:
                energies[i, j] = np.linalg.eigvalsh(hamiltonian(qx, qy)[1])[0]
    qs = np.meshgrid(q, q, indexing="ij")
    weights = [-np.cos(2 * np.pi * (i * qs[0] + j * qs[1])) for i, j in [(1, 0), (0, 1), (1, 1)]]

    def hopping(array):
        return np.array([np.mean(w * array) for w in weights])

    if with_response:
        return hopping(energies), hopping(log_scale_slopes), hopping(log_depth_slopes), [
            state(0, 0), state(0.5, 0)
        ]
    return hopping(energies)


def rounded(value):
    if isinstance(value, (float, np.floating)):
        return float(f"{value:.8g}")
    if isinstance(value, (list, tuple, np.ndarray)):
        return [rounded(i) for i in value]
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    return value


def compute(p):
    h = p["planck_J_s"]
    a0, a1 = p["depth_recoil_reference_spacings_nm"]
    recoil_hz = h / (8 * p["mass_kg"] * (a0 * 1e-9) ** 2)
    n = p["brillouin_samples_per_axis"]
    basis = make_basis(p["plane_wave_cutoff"])

    def periods(angle):
        half = math.radians(angle / 2)
        return p["wavelength_nm"] / (2 * np.array([math.sin(half), math.cos(half)]))

    lengths = periods(p["angle_deg"])
    rows = {}
    for setting in p["settings"]:
        d2, d1 = setting["depths"]
        depths = (d2, d1 * (a0 / a1) ** 2)
        modes = len(setting["fit_Hz"])
        j = recoil_hz * spectrum(basis, lengths, a0, depths, n)[:modes]
        cutoff_test = recoil_hz * spectrum(make_basis(3), lengths, a0, depths, n)[:modes]
        rows[setting["name"]] = {
            "predicted_Hz": j, "withheld_walk_Hz": setting["fit_Hz"],
            "model_minus_data_Hz": j - setting["fit_Hz"],
            "maximum_change_cutoff_3_to_4_Hz": max(abs(cutoff_test - j)),
        }
    center = p["settings"][0]["depths"][0]
    hop, slope, depth_slope, edge = spectrum(basis, lengths, a0, (center, 0), n, True)
    hop_hz, slope_hz, depth_hz = (v * recoil_hz for v in (hop, slope, depth_slope))
    assert np.allclose(slope, -2 * hop + 2 * depth_slope, atol=1e-12)
    dilation = 0.003
    plus = spectrum(basis, lengths * np.exp(dilation), a0, (center, 0), n)
    minus = spectrum(basis, lengths * np.exp(-dilation), a0, (center, 0), n)
    finite_slope = (plus - minus) / (2 * dilation) * recoil_hz
    assert max(abs(finite_slope - slope_hz)) < 0.02
    finer_grid = spectrum(basis, lengths, a0, (center, 0), n + 4) * recoil_hz
    corners = []
    at = p["angle_deg"]
    for d2 in (center - p["square_depth_width"], center + p["square_depth_width"]):
        for angle in (at - p["angle_width_deg"], at + p["angle_width_deg"]):
            est = recoil_hz * spectrum(basis, periods(angle), a0, (d2, 0), n)
            corners.append([d2, angle, est[0], est[1], est[1] / est[0]])
    qdiff = np.subtract(edge[1], edge[0])
    ratio = hop[1] / hop[0]
    exp_ratio = p["square_fit_ratio_in_text"][0]
    force_contrast = -qdiff[1] * recoil_hz * h / (a0 * 1e-9)
    assert 7e-25 < force_contrast < 9e-25
    return rounded({
        "recoil_Hz": recoil_hz, "periods_nm_short_long": lengths, "settings": rows,
        "square_short_to_long_comparison": {
            "predicted_long_over_short": ratio, "published_long_over_short": p["square_fit_ratio_in_text"],
            "geometry_log_secant_calculated": math.log(ratio) / math.log(lengths[1] / lengths[0]),
            "geometry_log_secant_data": math.log(exp_ratio) / math.log(lengths[1] / lengths[0]),
            "sensitivity_corners_depth_angle_Jshort_Jlong_ratio": corners,
        },
        "isotropic_log_strain_fixed_depth_square": {
            "dJ_over_h_per_log_scale_short_long_diagonal_Hz": slope_hz,
            "dJ_over_h_per_log_depth_Hz": depth_hz,
            "log_hopping_slope_short_long_diagonal": slope / hop,
            "central_difference_log_step": dilation, "central_difference_slopes_Hz": finite_slope,
            "maximum_change_12_to_16_q_grid_Hz": max(abs(finer_grid - hop_hz)),
            "band_edge_minus_center_energy_Hz": qdiff[0] * recoil_hz,
            "band_edge_minus_center_strain_slope_Hz": qdiff[1] * recoil_hz,
            "band_edge_minus_center_force_N_at_nominal_scale": force_contrast,
            "same_baseline_short_hop_slope_by_log_depth_control_Hz": [
                [b, slope_hz[0] + b * depth_hz[0]] for b in p["strain_comparison_log_depth_slopes"]
            ],
        },
    })


def equivalent(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(equivalent(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)):
        if 0 < abs(a) < 1e-18:
            return math.isclose(a, b, rel_tol=2e-6)
        return math.isclose(a, b, rel_tol=2e-6, abs_tol=1e-11)
    return a == b


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    output = compute(json.loads((ROOT / "inputs.json").read_text(encoding="utf-8")))
    path = ROOT / "results.json"
    if args.check:
        if not equivalent(output, json.loads(path.read_text(encoding="utf-8"))):
            raise SystemExit("3119 mismatch")
        print("3119 main check OK")
    else:
        path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
