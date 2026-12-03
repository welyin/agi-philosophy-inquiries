"""Predict two opposite calorimeter signals from the parity sectors of a real lattice."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def stiffness(count, outer, middle=0):
    matrix = np.zeros((count, count))
    for i in range(count - 1):
        difference = np.zeros(count)
        difference[i:i + 2] = [1, -1]
        matrix += np.outer(difference, difference)
    matrix[0, 0] += outer
    matrix[-1, -1] += middle
    return matrix


def occupations(frequency, temperature):
    return 1 / np.expm1(frequency / temperature)


def thermo(frequency, temperature):
    x = frequency / temperature
    n = occupations(frequency, temperature)
    u = np.sum(frequency * (n + 0.5))
    s = np.sum(x * n - np.log(-np.expm1(-x)))
    return np.array([u, s, np.sum(x*x*n*(1+n)), u - temperature*s])


def verify():
    nx, ny = 64, 32
    temperatures = [0.15, 0.2, 0.3]
    half = nx // 2
    full = stiffness(nx, 2, 2)
    free = stiffness(half, 2, 0)
    pinned = stiffness(half, 2, 2)
    yaxis = stiffness(ny, 2, 2)
    ey = np.linalg.eigvalsh(yaxis)
    half_identity = np.eye(half)
    even = np.vstack([half_identity, half_identity[::-1]]) / np.sqrt(2)
    odd = np.vstack([half_identity, -half_identity[::-1]]) / np.sqrt(2)
    assert np.max(np.abs(even.T @ full @ even - free)) < 3e-14
    assert np.max(np.abs(odd.T @ full @ odd - pinned)) < 3e-14
    assert np.max(np.abs(even.T @ full @ odd)) < 3e-14

    def spectrum(matrix):
        values, vectors = np.linalg.eigh(matrix)
        frequencies = np.sqrt(values[:, None] + ey[None, :])
        assert frequencies.min() > 0
        return frequencies, vectors

    wj, _ = spectrum(full)
    wf, vf = spectrum(free)
    wp, vp = spectrum(pinned)
    np.testing.assert_allclose(np.sort(wj.ravel()),
                               np.sort(np.concatenate([wf.ravel(), wp.ravel()])), atol=2e-13)
    rows = {}
    for t in temperatures:
        j, f, p = thermo(wj, t), thermo(wf, t), thermo(wp, t)
        np.testing.assert_allclose(j, f + p, rtol=2e-13, atol=3e-12)
        # An instantaneous pin costs +sum_y <x_edge^2> in units hbar*sqrt(k/m);
        # releasing the odd half costs the corresponding negative expectation.
        def boundary_sum(w, vectors):
            return np.sum(vectors[-1, :, None]**2 * (occupations(w, t) + 0.5) / w)

        w_pin, w_free = boundary_sum(wf, vf), -boundary_sum(wp, vp)
        delta = p - f
        assert w_pin > delta[3] and w_free > -delta[3]
        assert delta[1] < 0 and delta[2] < 0 and w_pin + w_free > 0
        rows[str(t)] = {
            "joined_entropy_kB": round(j[1], 8),
            "joined_heat_capacity_kB": round(j[2], 8),
            "reversible_heat_into_grid_free_J": round(-t * delta[1], 8),
            "reversible_heat_into_grid_pin_J": round(t * delta[1], 8),
            "third_thermometer_C_free_joined_pin_kB":
                [round(x, 8) for x in [2*f[2], j[2], 2*p[2]]],
            "reversible_work_on_grid_free_pin_J": [round(x, 8) for x in [-delta[3], delta[3]]],
            "sudden_work_on_grid_free_pin_J": [round(x, 8) for x in [w_free, w_pin]],
            "heat_sum_into_grid_after_two_separate_sudden_steps_and_relaxation_J":
                round(-(w_pin + w_free), 8)}
    return {"Nx": nx, "Ny": ny, "area_in_spacing_squared": nx*ny, "outer_spring_over_kappa": 2,
            "centre_anchor_spring_over_kappa": 2, "dimensionless": "hbar sqrt(kappa/m)=J",
            "positive_frequency_min_joined_free_pin": [round(float(w.min()), 8) for w in [wj,wf,wp]],
            "by_kBT_over_J": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    data = json.dumps(verify(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path = HERE / "independent_results.json"
    if checking:
        if path.read_text(encoding="utf-8") != data:
            raise SystemExit("independent result mismatch")
    else:
        path.write_text(data, encoding="utf-8")
    print(hashlib.sha256(data.encode("utf-8")).hexdigest()[:12])


if __name__ == "__main__":
    main()
