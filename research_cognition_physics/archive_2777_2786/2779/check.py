"""Check material clocks, null radar and every old relay route."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check():
    cfg = read(HERE / "inputs.json")
    fixture = read(HERE / cfg["fixture"])
    dispatch = read(HERE / cfg["dispatch"])
    assert (HERE / cfg["fixture"]).resolve() == (HERE / cfg["dispatch"]).resolve().parent.joinpath(dispatch["fixture"]).resolve()
    c, m, w = cfg["c0"], cfg["mass"], cfg["omega"]
    e0 = m * c ** 2 + w * cfg["clock_action"]
    assert e0 > 0
    anchors, docks = np.array(fixture["anchors"]), np.array(fixture["relation_docks"])
    distance = np.linalg.norm(docks[:, None, :] - anchors, axis=2)
    hops = np.array(fixture["one_way_exchange_counts"])
    step = distance / hops
    slot = fixture["clock_slot"]
    speed, dwell, ramp = cfg["cruise_speed"], cfg["gate_dwell_total"], cfg["ramp_duration_each"]
    cruise = step / speed - ramp
    slack = slot - (dwell + 2 * ramp + cruise)
    assert 0 < speed < c and (cruise > 0).all() and (slack > 0).all()
    np.testing.assert_allclose(speed * (ramp + cruise) * hops, distance)
    np.testing.assert_allclose((2 * ramp + cruise + dwell + slack) * hops, slot * hops)
    assert dispatch["replays"] == 9
    moving = []
    for setting, x in enumerate(docks - anchors[-1]):
        event_time = hops[setting, -1] * slot + cfg["probe_wait_after_arrival"]
        for velocity in map(np.array, cfg["observer_velocities"]):
            speed2 = velocity @ velocity
            gamma = 1 / math.sqrt(1 - speed2 / c ** 2)
            p = gamma * e0 / c ** 2 * velocity
            h = math.sqrt(c ** 2 * (p @ p) + e0 ** 2)
            np.testing.assert_allclose(c ** 2 * p / h, velocity)
            tick_rate = e0 / h
            direction = velocity / math.sqrt(speed2)
            spatial = x - velocity * event_time
            spatial += (gamma - 1) * direction * (direction @ spatial)
            tprime = gamma * (event_time - velocity @ x / c ** 2)
            # Independent ray-intersection solve in lab coordinates, with no clock transform.
            coefficients = [c*c - speed2, -2 * (c*c*event_time - velocity @ x),
                            c*c*event_time**2 - x@x]
            low, high = np.sort(np.roots(coefficients))
            assert 0 < low < event_time < high
            for moment in [low, high]:
                np.testing.assert_allclose(np.linalg.norm(x - velocity * moment), c * abs(event_time - moment))
            center = tick_rate * (low + high) / 2
            radius = tick_rate * c * (high - low) / 2
            np.testing.assert_allclose([center, radius], [tprime, np.linalg.norm(spatial)])
            np.testing.assert_allclose(c*c*tprime**2 - spatial@spatial, c*c*event_time**2 - x@x)
            sep_gap = (low + high) / 2 - center
            assert sep_gap > 2 * cfg["clock_read_error"]
            moving.append({"dock": dispatch["settings"][setting], "velocity": velocity.tolist(),
                           "t_lab": event_time, "emit_lab": low, "receive_lab": high,
                           "clock_radar_midpoint": center, "clock_radar_radius": radius,
                           "separable_clock_midpoint_gap": sep_gap})
    gamma_car = 1 / math.sqrt(1 - speed ** 2 / c ** 2)
    return {"min_slot_slack": float(slack.min()), "min_cruise_duration": float(cruise.min()),
            "slot_gate_dwell": dwell, "peak_kinetic_energy_per_shuttle": (gamma_car - 1) * e0,
            "peak_momentum_per_shuttle": gamma_car * e0 * speed / c ** 2,
            "all_12_corrected_half_echoes": (slot * hops).tolist(), "moving_holdouts": moving}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = check()
    path = HERE / "results.json"
    if args.write:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        stored = read(path)
        for key in result:
            if key == "moving_holdouts":
                assert len(stored[key]) == len(result[key])
                for a, b in zip(stored[key], result[key]):
                    assert a["dock"] == b["dock"]
                    for field in b.keys() - {"dock"}:
                        np.testing.assert_allclose(a[field], b[field], atol=1e-11, rtol=1e-11)
            else:
                np.testing.assert_allclose(stored[key], result[key], atol=1e-11, rtol=1e-11)
    print(json.dumps(result, ensure_ascii=False))
