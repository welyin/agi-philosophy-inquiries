"""Follow a constant beat along a shape-changing, one-photon thermal rectangle."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


RESULT = Path(__file__).with_name("independent_results.json")
MODE = np.array([[2, 1], [1, 2]])


def energy(lengths):
    return np.sqrt(np.sum((MODE / lengths[:, None, :]) ** 2, axis=-1) / 5)


def trajectory(count, bounds):
    r = np.exp(np.linspace(*np.log(bounds), count))
    test_lengths = np.column_stack([np.sqrt(r), 1 / np.sqrt(r)])
    trial = energy(test_lengths)
    gap_at_unit_area = trial[:, 1] - trial[:, 0]
    scale = gap_at_unit_area / gap_at_unit_area[0]
    return test_lengths * scale[:, None]


def observations(points):
    e = energy(points)
    gap = e[:, 1] - e[:, 0]
    area = points.prod(axis=1)
    beta = np.log(3.0) / gap[0]
    population = 1 / (1 + np.exp(beta * gap))
    index = np.array([0, -1])
    normalized_sq = 5 * e ** 2
    inv = np.linalg.solve((MODE ** 2).astype(float), normalized_sq.T).T
    spectroscopic_area = 1 / np.sqrt(inv.prod(axis=1))
    assert np.allclose(spectroscopic_area, area)
    assert np.allclose(gap, gap[0]) and np.allclose(population, 0.25)
    probabilities = np.column_stack([1 - population, population])
    entropy = -np.sum(probabilities * np.log(probabilities), axis=1)
    assert np.ptp(entropy) < 1e-12
    holdout = e[-1] - e[0]
    assert np.isclose(holdout[0], holdout[1])
    assert np.allclose(np.sum(probabilities * e, axis=1)[index] @ [-1, 1], holdout[0])

    # Component work on the photon. dE / d log L_i at fixed other wall.
    contributions = -(MODE[None, :, :] / points[:, None, :]) ** 2 / (5 * e[:, :, None])
    logs = np.log(points)
    work = np.sum((contributions[1:] + contributions[:-1])
                  * np.diff(logs, axis=0)[:, None, :] / 2, axis=0)
    assert np.allclose(work.sum(axis=1), holdout, atol=1e-8)
    assert np.sign(work[0, 0] - work[1, 0]) != np.sign(work[0, 1] - work[1, 1])
    return {"area": area[index], "low_energy": e[index, 0], "high_energy": e[index, 1],
            "beta_gap": beta * gap[0], "beta": beta, "upper_population": population[0],
            "single_photon_entropy": entropy[0], "work_per_photon": holdout[0],
            "wall_work_per_mode_xy": work, "x_wall_work_difference": work[0, 0] - work[1, 0]}


def serial(x):
    return np.round(x, 10).tolist()


def calculate():
    bounds = [5 / 4, 4 / 3]
    coarse = observations(trajectory(2049, bounds))
    fine = observations(trajectory(4097, bounds))
    assert np.max(np.abs(coarse["wall_work_per_mode_xy"] - fine["wall_work_per_mode_xy"])) < 1e-8
    relative = np.diff(fine["area"])[0] / fine["area"][0]
    delta_x = 0.01
    return {"round": 2645, "aspect_interval": bounds, **{k: serial(v) for k, v in fine.items()},
            "relative_area_change": serial(relative), "equilibrium_heat_one_photon": 0,
            "maximum_endpoint_population_error_if_abs_beta_gap_error_0_01": delta_x / 4,
            "maximum_endpoint_entropy_error_if_abs_beta_gap_error_0_01":
                serial(delta_x * (np.log(3) + delta_x) / 4)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = calculate()
    raw = (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    if args.check:
        assert json.loads(RESULT.read_text(encoding="utf-8")) == data
    else:
        RESULT.write_bytes(raw)
    print("2645 independent", hashlib.sha256(raw).hexdigest()[:12])
