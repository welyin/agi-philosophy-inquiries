"""Hard-wall matrix elements, spectral curvature and an independent real mirror control."""
import argparse
import hashlib
import json
from math import exp, log, pi
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
AIRY = [2.338107410459767, 4.087949444130971, 5.520559828095551, 6.786708090071759]


def neat(x):
    return round(float(x), 8)


def box_matrices(n, length=28.):
    k = np.arange(1, n + 1, dtype=int)
    diff, total = abs(k[:, None] - k), k[:, None] + k
    h = np.arange(2 * n + 1)
    first = np.full(2 * n + 1, length / 2.)
    second = np.full(2 * n + 1, length ** 2 / 3.)
    parity = (-1.) ** h[1:]
    first[1:] = length * (parity - 1.) / (pi * h[1:]) ** 2
    second[1:] = 2 * length ** 2 * parity / (pi * h[1:]) ** 2
    kin = np.diag((pi * k / length) ** 2)
    x = first[diff] - first[total]
    x2 = second[diff] - second[total]
    left = np.sqrt(2 / length) * pi * k / length
    return kin, x, x2, left, left * (-1.) ** k


def bouncer(matrices, epsilon):
    kin, x, x2, left, right = matrices
    e, v = np.linalg.eigh(kin + x + epsilon * x2)
    v = v[:, :4]
    amplitudes = abs(left @ v)
    mean_force = 1. + 2 * epsilon * np.einsum("in,ij,jn->n", v, x, v)
    force_balance_error = max(abs(amplitudes ** 2 - (right @ v) ** 2 - mean_force))
    assert force_balance_error < 0.002 and max(abs(right @ v)) < 0.001
    return (e[2] - e[0]) / (e[3] - e[0]), amplitudes[2] / amplitudes[3], force_balance_error


def run():
    a1, _, a3, a4 = AIRY
    airy_ratio = (a3 - a1) / (a4 - a1)
    spectrum_slope = 8 * (a3 - a4) / 15
    pulse_slope = 2 * (a3 - a4) / 3
    rows = []
    for n in (96, 144):
        mat = box_matrices(n)
        f0, b0, _ = bouncer(mat, 0.)
        assert abs(f0 - airy_ratio) < 2e-6
        samples = [bouncer(mat, eps) for eps in (0.0001, 0.0002, 0.005)]
        # From the confining side only; linear extrapolation removes first-order step error.
        f1, b1, _ = samples[0]
        f2, b2, _ = samples[1]
        fs = 2 * log(f1 / f0) / .0001 - log(f2 / f0) / .0002
        bs = 2 * log(b1 / b0) / .0001 - log(b2 / b0) / .0002
        assert abs(fs - spectrum_slope) < 0.0002 and abs(bs - pulse_slope) < 0.003
        f, b, err = samples[-1]
        rows.append({
            "sine_basis_size": n, "frequency_log_slope_right": neat(fs),
            "wall_matrix_log_slope_right": neat(bs), "slope_ratio": neat(bs / fs),
            "at_epsilon_005_log_ratio_residual_vs_5_over_4": neat(log(b / b0) - 1.25 * log(f / f0)),
            "finite_box_force_balance_error_eps005": neat(err)
        })
    # One printed marginal width for each reported Rabi-fitted frequency, with no covariance assumed.
    shifts = [log(r / airy_ratio) for r in
              [(464.1 - 1.2) / (648.8 + 1.6), 464.1 / 648.8, (464.1 + 1.2) / (648.8 - 1.6)]]
    # Bosina Table 4.18, runs 4.246 and 4.288 (transmission is normalized).
    dy = .924 - .717
    minimum_dy = dy - .055 - .033
    max_dv2 = (1.452 - 1.444) + .001 + .001
    max_dv4 = (.0041 - .0033) + .0002 + .0002
    return {
        "round": 2401, "dimensionless_linear_reference": neat(airy_ratio),
        "analytic_slopes": [neat(spectrum_slope), neat(pulse_slope), 1.25],
        "two_truncations_sine_hamiltonian": rows,
        "printed_two_frequencies_Hz": [[464.1, 1.2], [648.8, 1.6]],
        "log_frequency_ratio_minus_linear_low_center_high": list(map(neat, shifts)),
        "first_order_wall_strength_ratio_low_center_high": [neat(exp(1.25 * s)) for s in shifts],
        "table_4_18_source": {
            "run_ids": ["4.246", "4.288"], "frequency_Hz": 392.614,
            "counts": [847, 401], "live_s": [57139.5, 21280.0],
            "normalized_transmission_halfwidths": [[.717,.033],[.924,.055]],
            "region_II_mm_per_s": [[1.452,.001],[1.444,.001]],
            "region_IV_mm_per_s": [[.0041,.0002],[.0033,.0002]],
            "abs_transmission_change_center": neat(dy), "smallest_change_in_printed_rectangle": neat(minimum_dy),
            "region_II_only_required_Lipschitz_per_mm_s": neat(minimum_dy/max_dv2),
            "two_region_l1_required_Lipschitz_per_mm_s": neat(minimum_dy/(max_dv2+max_dv4))
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    data = (json.dumps(run(), indent=2, allow_nan=False) + "\n").encode()
    out = HERE / "independent_results.json"
    if cli.parse_args().check:
        if out.read_bytes() != data:
            raise SystemExit("2401 independent frozen result mismatch")
    else:
        with out.open("xb") as file:
            file.write(data)
    print("2401 independent", hashlib.sha256(data).hexdigest()[:12])
