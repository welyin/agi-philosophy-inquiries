"""Reproduce the frozen early-P0 / late nonzero-order split on public Cs counts."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
import zipfile

import numpy as np


DOWNLOAD = "https://researchdata.durham.ac.uk/downloads/r1r207tp38t"
MD5 = "354ca492de0f5ec18444aa8e1710f5c8"
OUTPUT = Path(__file__).with_name("diffraction_results.json")
PLANCK = 6.62607015e-34
BOLTZMANN = 1.380649e-23
MASS = 132.90545196 * 1.66053906660e-27
WAVELENGTH = 881e-9
RECOIL_HZ = PLANCK / (2 * MASS * WAVELENGTH**2)


def measurements(data):
    if hashlib.md5(data).hexdigest() != MD5:
        raise ValueError("Public dataset checksum differs from the frozen release")
    with zipfile.ZipFile(io.BytesIO(data)) as release:
        filename = "Figure 3/Fig3b - Expt.txt"
        raw = np.loadtxt(io.StringIO(release.read(filename).decode("ascii")))
    np.testing.assert_array_equal(raw[0, 1:], np.arange(-4, 5))
    np.testing.assert_array_equal(raw[1:, 0], np.arange(15))
    np.testing.assert_allclose(raw[1:, 1:].sum(axis=1), 1, atol=3e-6)
    return raw[1:, 0], raw[1:, 1:]


def populations(depth_uK, times_us, max_order=20):
    orders = np.arange(-max_order, max_order + 1)
    kinetic = 4 * RECOIL_HZ * orders**2
    coupling = -BOLTZMANN * depth_uK * 1e-6 / (4 * PLANCK)
    hopping = np.diag(np.full(2 * max_order, coupling), 1)
    frequencies, states = np.linalg.eigh(np.diag(kinetic) + hopping + hopping.T)
    phase = np.exp(-2j * np.pi * np.outer(times_us * 1e-6, frequencies))
    amplitudes = (phase * states[max_order]) @ states.T
    return abs(amplitudes)**2


def fit_single_depth(times, zero_mode):
    # Look for aliases on a broad depth interval before refining its best grid cell.
    def loss(depth):
        predicted = populations(depth, times)[:, 20]
        return np.sum((predicted - zero_mode)**2)

    grid = np.linspace(0, 20, 401)
    losses = np.array([loss(depth) for depth in grid])
    best = int(np.argmin(losses))
    assert 0 < best < len(grid) - 1
    lo, hi = grid[best - 1], grid[best + 1]
    for _ in range(45):
        left, right = (2 * lo + hi) / 3, (lo + 2 * hi) / 3
        if loss(left) < loss(right):
            hi = right
        else:
            lo = left
    return (lo + hi) / 2


def rms(residual):
    return float(np.sqrt(np.mean(residual**2)))


def summarize(data):
    times, observed = measurements(data)
    depth = fit_single_depth(times[:8], observed[:8, 4])
    full = populations(depth, times)
    visible = full[:, 16:25]
    held_orders = np.r_[:4, 5:9]
    residual = visible[8:, held_orders] - observed[8:, held_orders]
    largest = np.unravel_index(np.argmax(abs(residual)), residual.shape)
    pairs = residual[:, :4][:, ::-1] + residual[:, 4:]
    # Tests made without fitting high orders, normalising to a detection window,
    # importing authors' model curve, or fitting the illumination pulse width.
    np.testing.assert_allclose(full, full[:, ::-1], atol=2e-13)
    np.testing.assert_allclose(full.sum(axis=1), 1, atol=2e-13)
    np.testing.assert_allclose(visible, populations(-depth, times)[:, 16:25], atol=2e-13)
    trunc_delta = np.max(abs(visible - populations(depth, times, 14)[:, 10:19]))
    assert trunc_delta < 1e-10
    return {
        "release_md5": MD5,
        "recoil_hz": RECOIL_HZ,
        "early_8_zero_order_depth_microkelvin": depth,
        "early_zero_order_rms": rms(visible[:8, 4] - observed[:8, 4]),
        "late_56_individual_nonzero_orders_rms": rms(residual),
        "late_mean_absolute_error": float(np.mean(abs(residual))),
        "late_28_summed_pairs_rms": rms(pairs),
        "late_order_pair_summed_rms_1_2_3_4": np.sqrt(np.mean(pairs**2, axis=0)).tolist(),
        "late_largest_error_time_us": int(times[8 + largest[0]]),
        "late_largest_error_order": int(held_orders[largest[1]] - 4),
        "late_largest_absolute_error": float(abs(residual[largest])),
        "late_max_probability_outside_documented_orders": float(max(1 - visible[8:].sum(axis=1))),
        "late_reported_max_single_side_asymmetry": float(np.max(abs(observed[8:, :4][:, ::-1] - observed[8:, 5:]))),
        "predicted_late_sum_fourth_orders_max": float(max(visible[8:, 0] + visible[8:, 8])),
        "reported_late_sum_fourth_orders_max": float(max(observed[8:, 0] + observed[8:, 8])),
        "end_exp_pair_sums_1_2_3_4": (observed[-1, :4][::-1] + observed[-1, 5:]).tolist(),
        "end_predicted_pair_sums_1_2_3_4": (visible[-1, :4][::-1] + visible[-1, 5:]).tolist(),
        "max_truncation_error_14_vs_20": float(trunc_delta),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="Unmodified publisher download")
    source.add_argument("--fetch", action="store_true", help="Read the publisher download into memory")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.archive:
        data = args.archive.read_bytes()
    else:
        with urlopen(DOWNLOAD, timeout=40) as response:
            data = response.read()
    result = summarize(data)
    if args.check:
        expected = json.loads(OUTPUT.read_text(encoding="utf-8"))
        assert result.keys() == expected.keys()
        assert expected["release_md5"] == result["release_md5"]
        for key in result.keys() - {"release_md5"}:
            np.testing.assert_allclose(result[key], expected[key], atol=1e-7, rtol=1e-8)
        print("PASS: early zero order fit and all late nonzero diffraction orders")
    else:
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
