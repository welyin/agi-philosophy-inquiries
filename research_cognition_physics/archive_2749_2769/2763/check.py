"""Two timelike route comparisons using exact Levi-Civita connection of a test metric."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def direction_connection(position, direction, ax, by):
    # g_tz = ax*x^2 + by*y^2 in the (+---) chart.
    x, y = position[1:3]
    offdiag = ax*x*x + by*y*y
    metric = np.diag([1., -1., -1., -1.])
    metric[0, 3] = metric[3, 0] = offdiag
    derivative = np.zeros((4, 4, 4))
    for coord, change in [(1, 2*ax*x), (2, 2*by*y)]:
        derivative[coord, 0, 3] = derivative[coord, 3, 0] = change
    first_kind = 0.5*(np.einsum("a,abc->cb", direction, derivative) +
                      np.einsum("a,bac->cb", direction, derivative) -
                      np.einsum("a,cab->cb", direction, derivative))
    return np.linalg.solve(metric, first_kind)


def transport_leg(initial, start, step, ax, by, count):
    state = initial.copy()
    increment = step / count
    for substep in range(count):
        pos = start + substep*increment
        mat0 = -direction_connection(pos, increment, ax, by)
        mat_mid = -direction_connection(pos + increment/2, increment, ax, by)
        mat1 = -direction_connection(pos + increment, increment, ax, by)
        k1 = mat0 @ state
        k2 = mat_mid @ (state + k1/2)
        k3 = mat_mid @ (state + k2/2)
        k4 = mat1 @ (state + k3)
        state += (k1+2*k2+2*k3+k4)/6
    return state


def loop(axis, h, speed, ax, by, count):
    start = np.array([-h, 0., 0., 0.])
    r = np.array([h, 0., 0., 0.])
    r[axis] = speed*h
    l = r.copy()
    l[axis] *= -1
    def route(first, second):
        mid = transport_leg(np.eye(4), start, first, ax, by, count)
        return transport_leg(mid, start+first, second, ax, by, count)
    right, left = route(r, l), route(l, r)
    return np.linalg.solve(left, right)


def readings(h, speed, ax, by, count):
    eta = np.diag([1., -1., -1., -1.])
    hx, hy = (loop(axis, h, speed, ax, by, count) for axis in (1, 2))
    first = (eta @ (hy-np.eye(4)))[2, 3] / (2*speed*h*h)
    second = (eta @ (hx-np.eye(4)))[3, 1] / (2*speed*h*h)
    assert np.linalg.norm(hx.T @ eta @ hx-eta) < 1e-9
    assert np.linalg.norm(hy.T @ eta @ hy-eta) < 1e-9
    return np.array([first, second, first-second])


def run():
    spec = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf8"))
    fast = spec["diamond_speed"]
    records = []
    for ax, by in spec["orientations"]:
        vals = []
        for h in spec["half_durations"]:
            direct = readings(h, fast, ax, by, 16)
            refined = readings(h, fast, ax, by, 32)
            assert max(abs(direct-refined)) < 1e-9
            vals.append([round(float(z), 10) for z in refined])
        truth = np.array([by, -ax, ax+by])
        assert np.max(abs(np.array(vals[-1]) - truth)) < 2e-6
        if ax == 0:
            untouched = loop(1, spec["half_durations"][0], fast, ax, by, 16)
            assert np.array_equal(untouched, np.eye(4))
        records.append({"independent_metric": [ax, by], "curvature_at_center": truth.tolist(),
                        "finite_readings_by_half_duration": vals})
    mass = spec["two_target_mass"]
    s2 = spec["second_longitudinal_magnitude"] / spec["second_energy_gain"]
    k = 2*mass/s2
    assert np.isclose(k, 1.2) and np.isclose(mass**2-k*k, 1.6**2)
    weight = spec["time_weight_per_proper_volume"]
    source = np.array([-k*weight, k*weight])
    coupling = spec["independently_tested_coupling"]
    curvature = np.array([entry["finite_readings_by_half_duration"][-1][-1] for entry in records[:2]])
    matched = curvature - coupling*source
    crossed = curvature - coupling*source[::-1]
    assert max(abs(matched)) < 2e-6 and min(abs(crossed)) > .59
    budget = spec["registered_bound_example"]
    area, magnitude = budget["area"], budget["transported_curvature_norm"]
    per_loop = budget["dressed_curvature_variation"] + (
        np.expm1(area*magnitude)-area*magnitude+budget["holonomy_error"])/area
    return {"round": 2763, "loop_results": records, "source_covariant_03": source.round(10).tolist(),
            "same_orientation_residual": matched.round(10).tolist(),
            "withheld_reversed_source_residual": crossed.round(10).tolist(),
            "example_two_loop_error_contract": round(2*float(per_loop), 10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    blob = (json.dumps(run(), indent=2, ensure_ascii=False) + "\n").encode("utf8")
    path = Path(__file__).with_name("results.json")
    if args.check:
        assert path.read_bytes() == blob
    else:
        path.write_bytes(blob)
    print("2763 verified", hashlib.sha256(blob).hexdigest()[:12])
