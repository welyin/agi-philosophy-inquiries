"""Finite-resource compact U(1) section, round 2608. Requires NumPy."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def torus_operators(nx, ny):
    faces = nx * ny
    curl = np.zeros((2 * faces, faces), dtype=int)
    div = np.zeros((faces, 2 * faces), dtype=int)

    def vertex(x, y):
        return (y % ny) * nx + (x % nx)

    for y in range(ny):
        for x in range(nx):
            p = vertex(x, y)
            right, up = vertex(x + 1, y), vertex(x, y + 1)
            for a, end in ((p, right), (faces + p, up)):
                div[p, a], div[end, a] = -1, 1
            curl[[p, faces + right, up, faces + p], p] = [1, 1, -1, -1]
    assert not (div @ curl).any() and not curl.sum(axis=1).any()
    assert np.linalg.matrix_rank(curl[:, 1:]) == faces - 1
    return curl


def sector_quadrature(faces, weights, grid):
    """Fourier quadrature for F-1 independent angles; use a linear convolution."""
    theta = 2 * np.pi / faces
    # Represent each class by its principal integer in (-grid/2, grid/2].
    ticks = np.arange(-grid // 2 + 1, grid // 2 + 1)
    assert grid % 2 == 0 and grid % faces == 0 and grid > len(weights)
    wave = np.fft.ifft(weights, grid) * grid
    law = abs(wave[(ticks - grid // faces) % grid]) ** 2 / grid
    assert abs(law.sum() - 1) < 1e-12
    nf = faces - 1
    output_length = nf * (grid - 1) + 1
    pad = 1 << (output_length - 1).bit_length()
    total = np.fft.irfft(np.fft.rfft(law, pad) ** nf, pad)[:output_length]
    assert total.min() > -1e-12 and abs(total.sum() - 1) < 1e-11
    tick_sum = nf * ticks[0] + np.arange(output_length)
    last = grid // 2 - ((grid // 2 + tick_sum) % grid)
    assert not ((tick_sum + last) % grid).any()
    sector = (tick_sum + last) // grid
    return float(total[sector != 1].sum())


def run():
    nx, ny = SPEC["nx"], SPEC["ny"]
    curl = torus_operators(nx, ny)
    faces = nx * ny
    theta = 2 * math.pi / faces
    gap = faces * (1 - math.cos(theta))
    assert gap < 1 and faces >= 20
    output = {"faces": faces, "theta": theta, "wrong_sector_gap": gap,
              "rank_of_independent_closed_currents": faces - 1,
              "examples": {}}
    for width in SPEC["widths"]:
        n = np.arange(width)
        a = math.sqrt(2 / (width + 1)) * np.sin(math.pi * (n + 1) / (width + 1))
        v = float(a[1:] @ a[:-1])
        assert abs(v - math.cos(math.pi / (width + 1))) < 1e-14
        root = v ** (faces - 1)
        cost = (faces - 1) * (1 - v) + (1 - root)
        means = np.full(faces, float((a*a) @ n))
        variances = np.full(faces, float((a*a) @ (n - means[0])**2))
        means[0] = variances[0] = 0
        e_mean = curl @ means
        energy = float(e_mean @ e_mean + np.sum((curl * curl) @ variances))
        delta_e = 4 + 2 * (curl.T @ e_mean)
        assert abs(delta_e.mean() - 4) < 1e-11
        dmax = 8 * (width - 1) + 4
        bank = SPEC["read_bank_width"]
        delta_cost = faces * dmax / bank
        # Account for finite bank even if its under-read artificially improved the witness.
        r_max = (SPEC["epsilon_sector"] * gap - delta_cost) / (2 * faces)
        zero_trials = math.ceil(math.log(SPEC["alpha"]) / math.log1p(-r_max)) if r_max > 0 else None
        # Exact model moment incl. reader bank: each product a[n+1]a[n] is positive
        # after removing theta, so the finite bank can only lower the fringe here.
        grid_errors = {str(k): sector_quadrature(faces, a, k) for k in SPEC["quadrature_orders"]}
        assert all(-1e-11 <= x <= cost / gap + 1e-10 for x in grid_errors.values())
        write_energy_bound = 2 * faces * width**2
        output["examples"][str(width)] = {
            "nonroot_visibility": v, "root_visibility": root, "ideal_cost": cost,
            "certified_wrong_sector_upper": cost / gap, "read_bank_cost_error": delta_cost,
            "wrong_upper_if_using_model_read_fringe_and_two_sided_bank_errors": (cost + 2*delta_cost)/gap,
            "continuous_limit_quadratures_wrong_sector": grid_errors,
            "mean_electric_energy_in_kappa": energy, "upper_intermediate_energy_in_kappa": write_energy_bound,
            "write_bank_flat_width": 4 * write_energy_bound, "write_acceptance": 0.75,
            "unconditional_charge_closed_probe_work_mean_kappa": float(delta_e.mean() / 2),
            "two_nonroot_difference_loop_visibility": v*v,
            "root_and_nonroot_sum_loop_visibility": v ** (faces - 2),
            "zero_dark_trials_for_target_if_observed": zero_trials}
    return output


encoded = (json.dumps(run(), ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
output_file = HERE / "results.json"
if "--check" in sys.argv:
    old = json.loads(output_file.read_text(encoding="utf-8"))
    def verify(a, b):
        if isinstance(b, dict):
            assert a.keys() == b.keys()
            for k in b:
                verify(a[k], b[k])
        elif isinstance(b, float):
            assert math.isclose(a, b, rel_tol=2e-10, abs_tol=1e-11), (a, b)
        else:
            assert a == b, (a, b)
    verify(old, json.loads(encoded))
else:
    output_file.write_bytes(encoded)
print("PASS", hashlib.sha256(output_file.read_bytes()).hexdigest()[:12])
