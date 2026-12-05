"""Recompute the static dock and clock experiment from its published wiring."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def echo_slots(link_count, turnaround):
    """Follow a fresh occupied probe rail to the dock and back, one hop per tick."""
    position = 0
    ticks = 0
    for direction in (1, -1):
        for _ in range(link_count):
            position += direction
            ticks += 1
        if direction == 1:
            assert position == link_count
            ticks += turnaround
    assert position == 0
    return ticks


def reconstruct(anchors, times):
    weights = np.array([0.25] * 4 + [-1.0])
    numerator = weights @ np.sum(anchors[:5] ** 2, axis=1)
    denominator = weights @ times[:5] ** 2
    assert numerator > 0 and denominator > 0
    speed_sq = numerator / denominator
    matrix = 2 * (anchors[1:4] - anchors[0])
    offsets = np.sum(anchors[1:4] ** 2, axis=1) - anchors[0] @ anchors[0]
    coords = np.linalg.solve(matrix, offsets - speed_sq * (times[1:4] ** 2 - times[0] ** 2))
    return np.sqrt(speed_sq), coords, denominator


def speed_interval(distances, times, tolerance):
    """All samples must allow the same positive speed."""
    assert np.all(times > tolerance)
    return [float(np.max(distances / (times + tolerance))),
            float(np.min(distances / (times - tolerance)))]


def run():
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8-sig"))
    anchors = np.array(data["anchors"], dtype=float)
    docks = np.array(data["relation_docks"], dtype=float)
    toll = data["turnaround_slots"]
    tick = data["clock_slot"]
    error = data["half_echo_tolerance"]
    durations = np.array([[echo_slots(n, toll) for n in row]
                          for row in data["one_way_exchange_counts"]])
    times = (durations - toll) * tick / 2
    distances = np.linalg.norm(docks[:, None, :] - anchors, axis=2)
    speed, dock, denom = reconstruct(anchors, times[0])
    weights = np.array([0.25] * 4 + [1.0])
    bound = weights @ (2 * times[0, :5] * error + error ** 2)
    assert denom > bound
    calibration = [float(np.sqrt(3 / (denom + bound))),
                   float(np.sqrt(3 / (denom - bound)))]
    # Freeze the independently declared ports and first five echo measurements.
    holdout_distances = np.r_[distances[0, 5], distances[1]]
    holdout_times = np.r_[times[0, 5], times[1]]
    all_fit = speed_interval(distances, times, error)
    assert calibration[0] <= all_fit[0] <= all_fit[1] <= calibration[1]
    holdout_max = float(np.max(np.abs(holdout_times - holdout_distances / speed)))
    # Negative control: actual cargo arrives at the other dock and fires its rails.
    wrong_echo = times[1, 5]
    last_distance = distances[0, 5]
    latest = last_distance / calibration[0] + error
    assert wrong_echo > latest
    # Four cospherical anchors permit an inverted target and a different speed.
    target = docks[0]
    inverted = 3 * target / (target @ target)
    scale = np.sqrt(3 / (target @ target))
    ambiguity = np.linalg.norm(inverted - anchors[:4], axis=1) / scale - distances[0, :4]
    assert np.max(np.abs(ambiguity)) < 1e-12
    # The detector only copies total occupation. Check a coherent old partner.
    payload = np.array([1, 1j, -2, 3j], dtype=complex).reshape(2, 2) / np.sqrt(15)
    out = np.zeros((2, 2, 2, 2), dtype=complex)  # two rails, partner, flag
    for logical in range(2):
        n0, n1 = 1 - logical, logical
        out[n0, n1, :, n0 ^ n1] = payload[logical]
    assert np.allclose(np.stack([out[1, 0, :, 1], out[0, 1, :, 1]]), payload)
    assert np.linalg.norm(out[:, :, :, 0]) == 0
    return {"round": 2777, "half_echo_times": times.tolist(),
            "first_five_speed_estimate": round(float(speed), 9),
            "first_five_speed_interval": calibration,
            "first_port_reconstruction": dock.tolist(),
            "first_port_error": float(np.linalg.norm(dock - target)),
            "all_samples_common_speed_interval": all_fit,
            "holdout_max_time_error_at_point_estimate": holdout_max,
            "wrong_dock_holdout_excess_over_latest": float(wrong_echo - latest),
            "four_anchor_inversion_max_distance_error": float(np.max(np.abs(ambiguity)))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = run()
    output = HERE / "results.json"
    if args.write:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        saved = json.loads(output.read_text(encoding="utf-8"))
        assert saved.keys() == result.keys()
        for key in saved:
            np.testing.assert_allclose(result[key], saved[key], rtol=1e-10, atol=1e-12)
    print(f"2777 first-five speed {result['first_five_speed_estimate']:.7f}; joint check passed")
