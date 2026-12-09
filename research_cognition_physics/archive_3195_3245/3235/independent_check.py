"""Finite-q ice-loop form factors and independent magnetization noise test."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
VALUES = [(0.098, 0.31, 0.116), (0.002, 0.41, 0.130)]
AXES = np.array([[1., 1, 1], [1., -1, -1], [-1., 1, -1], [-1., -1, 1]]) / np.sqrt(3)
BOND_ANGSTROM = 4.34


def loss(freq):
    return sum(-np.imag(amplitude / (1 + 2j * np.pi * freq * tau) ** beta)
               for tau, beta, amplitude in VALUES)


def log_band(lo, hi):
    x, w = np.polynomial.legendre.leggauss(48)
    freq = np.exp((np.log(hi / lo) * x + np.log(hi * lo)) / 2)
    return float(w @ loss(freq) * np.log(hi / lo) / 2)


def results():
    f = [0.1, 1, 10, 100]
    reference = loss(1.0)
    spectrum = {str(k): dict(loss_emu_per_cm3=round(float(loss(k)), 9),
                             noise_relative_to_1Hz=round(float(loss(k) / (k * reference)), 9))
                for k in f}
    logbands = [(0.5, 5), (5, 50)]
    band_weights = [log_band(*b) for b in logbands]
    area_all = np.pi * sum(x[-1] for x in VALUES) / 2
    # Directed diamond-bond loop. Actual moment change on each edge is 2*mu times this direction.
    a, b, c = AXES[:3]
    step = np.array([a, -b, c, -a, b, -c])
    vertices = np.vstack([np.zeros(3), np.cumsum(step, axis=0)])
    assert np.allclose(vertices[-1], 0)
    centers = (vertices[:-1] + vertices[1:]) / 2
    area = np.cross(vertices[:-1], step).sum(axis=0) / 2
    direction_in_plane = (a - b) / np.linalg.norm(a - b)
    norms = {}
    for k in [0.025, 0.05, 0.10]:
        row = {}
        for name, axis in [("normal", AXES[3]), ("in_plane", direction_in_plane)]:
            wave = k * BOND_ANGSTROM * axis
            amplitude = np.exp(1j * (centers @ wave)) @ step
            projected = amplitude - (amplitude @ axis) * axis
            leading = np.cross(wave, area)
            total = np.vdot(projected, projected).real
            row[name] = dict(transverse_in_single_flip_units=round(float(total), 9),
                             small_q_prediction=round(float(leading @ leading), 9))
            if name == "normal":
                assert np.linalg.norm(amplitude) < 1e-14
        norms[str(k)] = row
    return dict(Cole_Davidson_inputs_1K=VALUES, point_noise=spectrum,
                band_fractions=np.round(np.array(band_weights) / area_all, 9).tolist(),
                upper_to_lower_band_noise_ratio=round(band_weights[1] / band_weights[0], 9),
                hoop_area_squared_in_bond_units=round(float(area @ area), 9),
                loop_form=norms, extra_noise_fraction_if_additive=round(5 / 6, 9),
                apparent_K=round(0.163 * 6, 3), empirical_band_limit_Hz=0.016)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE / "independent_results.json"
    data = json.loads(json.dumps(results()))
    if args.check:
        assert data == json.loads(path.read_text(encoding="utf-8"))
        print("3235 independent finite-q and noise OK")
    else:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
