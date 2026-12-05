"""Audit the reference chart using light-cone intersections and the Hamilton equations."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
C = 4.0


def energy(p, action):
    return math.hypot(C * np.linalg.norm(p), 16 + 1.7 * action)


def run():
    p = np.array([2.0, -1.0, 3.0])
    action = 0.7
    step = 1e-5
    physical_v = np.array([(energy(p + unit * step, action) - energy(p - unit * step, action))
                           / (2 * step) for unit in np.eye(3)])
    rate = (energy(p, action + step) - energy(p, action - step)) / (2 * step * 1.7)
    gamma = 1 / math.sqrt(1 - physical_v @ physical_v / C**2)
    assert abs(rate - 1 / gamma) < 2e-9
    # The chosen event and freely moving clock line are not collinear.
    event_time = 3.25
    event_pos = np.array([2.0, 4.0, -1.0])
    # Null crossings with line x(s) = v s, in the original time coordinate.
    poly = [C**2 - physical_v @ physical_v,
            2 * (event_pos @ physical_v - C**2 * event_time),
            C**2 * event_time**2 - event_pos @ event_pos]
    lo, hi = sorted(np.roots(poly))
    assert 0 < lo < event_time < hi
    radar_time = (lo + hi) * rate / 2
    radar_radius = C * (hi - lo) * rate / 2
    affine_time = gamma * (event_time - physical_v @ event_pos / C**2)
    radius_sq = (C * affine_time)**2 + event_pos @ event_pos - (C * event_time)**2
    assert abs(affine_time - radar_time) < 1e-8
    assert abs(radius_sq - radar_radius**2) < 1e-7
    wrong_time = (lo + hi) / 2
    assert abs(wrong_time - radar_time) > 0.1
    fixture = json.loads((HERE.parent / "2777" / "inputs.json").read_text(encoding="utf8"))
    delta = np.array(fixture["anchors"])[None, :, :] - np.array(fixture["relation_docks"])[:, None, :]
    lengths = np.linalg.norm(delta, axis=2) / np.array(fixture["one_way_exchange_counts"])
    slack = fixture["clock_slot"] - (0.0001 + 0.00005 + lengths / 3.2)
    assert np.min(slack) > 6e-5
    return {"reference_radar_time": float(radar_time), "reference_radar_radius": float(radar_radius),
            "uncoupled_clock_time_error": float(wrong_time - radar_time),
            "minimum_prior_hop_slack": float(np.min(slack))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = run()
    path = HERE / "independent_results.json"
    if args.write:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    else:
        old = json.loads(path.read_text(encoding="utf8"))
        for key in data:
            np.testing.assert_allclose(data[key], old[key], rtol=3e-8, atol=1e-10)
    print("2779 independent null, clock and prior-route checks passed")
