"""Four-mode commutator and a local Maxwell Weyl read, independently summed."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def inputs(name):
    return json.loads((HERE / ".." / str(name) / "inputs.json").read_text("utf-8"))


def coherent_half_box(shape, lengths, spacing, k, pair_x, pair_y):
    nx, ny, _ = shape
    jx, jy = round(lengths[0] / 2), round(lengths[1] / 2)
    mid = ny // 2
    my = np.arange(ny)
    # Direct half-window Fourier sum. The complete x,z sums are Kronecker symbols.
    half = np.exp(2j * np.pi * np.outer(my, np.arange(mid)) / ny).mean(axis=1)
    volume = math.prod(lengths)
    width = 0.1
    moments = []
    for ix in (0, jx, (-jx) % nx):
        dx = np.expm1(2j*np.pi*ix/nx) / spacing
        dy = np.expm1(2j*np.pi*my/ny) / spacing
        envelope = (half if ix else np.roll(half, jy) + np.roll(half, -jy))
        omega = np.sqrt(abs(dx)**2 + abs(dy)**2)
        use = omega > 0
        w = omega[use]
        # At kz=0 every E_z and B_y selects only z polarization.
        coeff = envelope[use]*(-1j*w-dx)*np.sinc(w*width/(2*np.pi))
        v = abs(coeff)**2/(2*volume*w)
        moments.append([float(v.sum()), float(np.dot(w, v))])
    variance, energy_weight = map(math.fsum, zip(*moments))
    opt = 2 / math.sqrt(variance)
    spectral_code_factor = np.sinc(k*width/(2*np.pi))**4
    gap = 2 * abs((pair_x.conjugate()*pair_y).imag) * opt**4 * math.exp(-2) * spectral_code_factor
    return {"duration": width, "variance": variance, "optimal_lambda": opt,
            "bounded_phase_contrast_abs": gap,
            "equal_control_field_mean_work": opt**2*energy_weight/2}


def box_witness(lengths, spacing):
    shape = tuple(round(size / spacing) for size in lengths)
    volume = math.prod(lengths)
    mode_count = math.prod(shape)
    # The gradient convention fixes the physically coincident link and plaquette.
    gradients = [np.expm1(2j * np.pi * np.arange(n) / n) / spacing for n in shape]
    yz = np.meshgrid(*gradients[1:], indexing="ij")
    totals = []
    max_norm_error = 0.0
    for dx in gradients[0]:
        d = np.stack([np.full_like(yz[0], dx), *yz], axis=-1)
        w2 = np.sum(abs(d) ** 2, axis=-1)
        use = w2 > 0.0
        w = np.sqrt(w2[use])
        d = d[use]
        # Construct the three-component transverse row explicitly.
        row = np.stack([d[:, 2], np.zeros_like(w), -1j * w - d[:, 0]], axis=-1)
        row -= (np.sum(row * d, axis=-1) / w**2)[:, None] * d.conj()
        v = np.sum(abs(row) ** 2, axis=-1) / (2 * volume * w)
        max_norm_error = max(max_norm_error, float(np.max(abs(
            np.sum(abs(row)**2, axis=-1) - abs(-1j*w-d[:, 0])**2))))
        totals.append([
            np.sum(v), np.dot(w, v), np.sum(w) / volume,
            np.sum((abs(d[:, 0]) ** 2 - abs(d[:, 1]) ** 2) / w) / volume,
        ])
    variance, energy_weight, vacuum_density, vacuum_anisotropy = map(
        math.fsum, zip(*totals))
    assert max_norm_error < 1e-11
    phase = math.pi * spacing
    k = 2 * math.sin(phase / 2) / spacing
    def optical_pair_x(sign):
        return (-1j*k-np.expm1(sign*1j*phase)/spacing) / math.sqrt(2*k*volume)
    pair_x = optical_pair_x(1) * optical_pair_x(-1)
    pair_y = -k / (2 * volume)
    off_diagonal = pair_x.conjugate() * pair_y
    assert abs(pair_x - 1j*(math.cos(phase)-1)/(volume*spacing)) < 1e-15
    lam = 2 / math.sqrt(variance)
    contrast = 2 * abs(off_diagonal.imag) * lam**4 * math.exp(-lam**2*variance/2)
    # Independent direct projector kernel in unit per-site canonical variables.
    axial_modes = [[sign*math.pi, 0, 0] for sign in (-1, 1)]
    axial_modes += [[0, sign*math.pi, 0] for sign in (-1, 1)]
    def kernel(point):
        return math.fsum(math.cos(np.dot(p, point)) for p in axial_modes) / mode_count
    def comm_at(y):
        return abs(kernel((spacing, y, 0)) - kernel((0, y, 0))) / spacing
    comm = comm_at(lengths[1]/2)
    assert abs(comm - comm_at(0)) < 1e-16
    return {
        "grid": list(shape), "vacuum_variance": variance,
        "vacuum_energy_density": vacuum_density,
        "vacuum_pressure_x_minus_y": vacuum_anisotropy,
        "canonical_grid_commutator_at_half_y_abs": comm,
        "physical_field_commutator_at_half_y_abs": comm / spacing**3,
        "lambda_max_contrast": lam, "bounded_phase_contrast_abs": contrast,
        "mean_energy_to_field_with_equal_control_branches": lam**2*energy_weight/2,
        "half_box_temporally_smeared": coherent_half_box(
            shape, lengths, spacing, k, pair_x, pair_y),
    }


def verify(actual, stored):
    if isinstance(actual, dict):
        assert actual.keys() == stored.keys()
        for key in actual:
            verify(actual[key], stored[key])
    elif isinstance(actual, float):
        assert math.isclose(actual, stored, rel_tol=1e-11, abs_tol=1e-14), (actual, stored)
    else:
        assert actual == stored


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    grid = inputs(2865)
    out = {key: box_witness([*size, grid["normal_length_in_inverse_mass"]],
                            grid["initial_spacing_times_mass"])
           for key, size in inputs(2857)["rectangles_in_inverse_higgs_mass"].items()}
    output = HERE / "independent_results.json"
    if args.check:
        verify(out, json.loads(output.read_text("utf-8")))
        print("Independent Maxwell readout checks passed")
    else:
        output.write_text(json.dumps(out, indent=2) + "\n", "utf-8")
