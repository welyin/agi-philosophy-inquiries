"""Finite null measurements in a paid rectangular Maxwell mode, in units L=c=C=1."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
SETTINGS = json.loads((BASE / "inputs.json").read_text(encoding="utf-8"))
AXES = np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1], [1, -1], [-1, 1]], float)
AXES /= np.linalg.norm(AXES, axis=1)[:, None]
NULL = np.column_stack((np.ones(8), AXES))
BOX = np.array([SETTINGS["time_interval"], SETTINGS["x_interval"], SETTINGS["y_interval"]])
NODES, WEIGHTS = np.polynomial.legendre.leggauss(20)


def multiplier(wave):
    # Center the convolution of the two opposite affine-weight ramps on each oriented ray.
    ell = SETTINGS["null_segment_over_L"]
    s = (NODES + 1) / 2
    char = np.exp(1j * ell * np.outer(NULL @ wave, s)) @ (WEIGHTS * (1 - s))
    return float(np.prod(abs(char)**2))


def box_face_difference(wave, index):
    mid = BOX.mean(axis=1)
    widths = np.diff(BOX, axis=1).ravel()
    result = 2j * np.sin(wave[index] * widths[index] / 2) * np.exp(1j * (wave @ mid))
    for axis in range(3):
        if axis != index:
            result *= np.sinc(wave[axis] * widths[axis] / (2 * np.pi))
    return result


def parts(null_readings):
    energy_y = (null_readings[2] + null_readings[3]) / 2
    time_x = (null_readings[0] - null_readings[1]) / 4
    stress_xy = (null_readings[4] + null_readings[5] - null_readings[6] - null_readings[7]) / 4
    return energy_y, time_x, stress_xy


def witness(wave, readings):
    ay, tx, xy = parts(readings)
    dt, dx, dy = np.diff(BOX, axis=1).ravel()
    return (ay * box_face_difference(wave, 1)
            - dx / dt * tx * box_face_difference(wave, 0)
            - dx / dy * xy * box_face_difference(wave, 2))


def field_samples(m, n, size):
    axis = np.arange(size) / size
    x, y = np.meshgrid(axis, axis, indexing="ij")
    X, Y = m * np.pi * x, n * np.pi * y
    norm = np.hypot(m, n)
    electric = np.sin(X) * np.sin(Y)
    bx = n / norm * np.sin(X) * np.cos(Y)
    by = -m / norm * np.cos(X) * np.sin(Y)
    # In a number-diagonal standing mode the electric-magnetic phase cross term vanishes.
    # Each in-plane null stress = E_z^2 + (n_x B_y - n_y B_x)^2 in calibrated units.
    readings = np.stack([electric**2 + (nx * by - ny * bx)**2 for nx, ny in AXES])
    return readings, (electric**2 + bx**2 + by**2) / 2


def mode_result(m, n):
    size = 24
    readings, energy = field_samples(m, n, size)
    assert abs(energy.mean() - 0.25) < 1e-14
    coeffs = np.fft.fft2(readings, axes=(-2, -1)) / size**2
    freqs = np.fft.fftfreq(size, 1 / size) * 2 * np.pi
    raw, blurred = 0j, 0j
    for ix, iy in zip(*np.where(np.max(abs(coeffs), axis=0) > 1e-12)):
        wave = np.array([0., freqs[ix], freqs[iy]])
        val = witness(wave, coeffs[:, ix, iy])
        raw += val
        blurred += multiplier(wave) * val
    assert abs(raw.imag) + abs(blurred.imag) < 1e-12
    return float(raw.real), float(blurred.real)


def compute():
    a, b = mode_result(2, 1), mode_result(1, 2)
    ax = multiplier(np.array([0, 4*np.pi, 0]))
    both = multiplier(np.array([0, 4*np.pi, 2*np.pi]))
    by = multiplier(np.array([0, 2*np.pi, 0]))
    assert abs(a[0] - (0.6 + 1/np.pi)) < 1e-12
    assert abs(a[1] - (0.6 * ax + both/np.pi)) < 1e-12
    assert abs(b[1] + 0.45 * by) < 1e-12
    scalar_terms = []
    for wave in np.array([[2., 5., -3.], [-9., 7., 1.], [0., -3., 4.], [22., 1., 2.]]):
        scalar_terms.append(abs(multiplier(wave) * witness(wave, 2 * (NULL @ wave)**2)))
    assert max(scalar_terms) < 1e-10
    ell = SETTINGS["null_segment_over_L"]
    lower = 0.6 * (1 - 2 * ell**2 * (4*np.pi)**2/9) + (1 - 2 * ell**2 * 20*np.pi**2/9) / np.pi
    assert a[1] >= lower > 0
    support_bound = ell * np.sum(abs(AXES), axis=0)
    assert np.min(BOX[1:,0] - support_bound) > 0
    assert np.max(BOX[1:,1] + support_bound) < 1
    return {"round": 2657, "raw_TM210": round(a[0], 10), "raw_TM120": round(b[0], 10),
            "common_window_TM210": round(a[1], 10), "common_window_TM120": round(b[1], 10),
            "strict_TM210_lower_bound": round(lower, 10),
            "at_least_one_channel_discrepancy_lower_bound": round(lower / 3.5, 10),
            "second_mode_to_first_holdout": round(b[1] / a[1], 10),
            "total_spatial_half_support_xy": np.round(support_bound, 10).tolist(),
            "sampled_scalar_max_abs": round(float(max(scalar_terms)), 12)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    mode = parser.parse_args()
    data = compute()
    encoded = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    result = BASE / "results.json"
    if mode.check:
        if json.loads(result.read_text(encoding="utf-8")) != data:
            raise SystemExit("2657 replay differs")
    else:
        result.write_text(encoded, encoding="utf-8")
    print("2657 main", hashlib.sha256(encoded.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
