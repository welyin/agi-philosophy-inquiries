"""Propagate null rays to a static laboratory screen through two harmonic pumps."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def envelope(u):
    if 0.0 < u < 1.0:
        return math.exp(1 - 1 / (4 * u * (1 - u)))
    return 0.0


def read_screen(config, gamma, sign, steps):
    a = config["on_axis_field"]
    b = config["born_infeld_scale"]
    separation = config["entry_separation"]
    distance = config["static_screen_distance"]
    # Entries are x,y,dx/du,dy/du,v, with u=(t-z)/sqrt(2), v=(t+z)/sqrt(2).
    state = np.array([0., sign * separation / 2, 0., 0., 0.])

    def rate(u, state):
        x, y, vx, vy, _ = state
        weight = (envelope(u) / b) ** 2
        field_x, field_y = a + gamma * x, -gamma * y
        potential = weight * (field_x ** 2 + field_y ** 2)
        return np.array([vx, vy, weight * gamma * field_x,
                         -weight * gamma * field_y, (vx ** 2 + vy ** 2 + potential) / 2])

    dt = 1.0 / steps
    max_vprime = 0.
    for i in range(steps):
        u = i * dt
        k1 = rate(u, state)
        k2 = rate(u + dt / 2, state + dt * k1 / 2)
        k3 = rate(u + dt / 2, state + dt * k2 / 2)
        k4 = rate(u + dt, state + dt * k3)
        max_vprime = max(max_vprime, k1[4], k2[4], k3[4], k4[4])
        state += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    x, y, vx, vy, v = state
    end_vprime = (vx ** 2 + vy ** 2) / 2
    coast = (math.sqrt(2) * distance + v - 1) / (1 - end_vprime)
    assert max_vprime < 1 and end_vprime < 1 and coast > 0
    hit_u, hit_v = 1 + coast, v + coast * end_vprime
    assert abs((hit_v - hit_u) / math.sqrt(2) + distance) < 1e-12
    return np.array([x + coast * vx, y + coast * vy, (hit_v + hit_u) / math.sqrt(2),
                     hit_u, max_vprime])


def run():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    result = {}
    for name, gamma in [("uniform", 0.), ("quadrupole", cfg["quadrupole"])]:
        estimates = []
        for n in cfg["steps"]:
            plus = read_screen(cfg, gamma, 1, n)
            minus = read_screen(cfg, gamma, -1, n)
            assert np.allclose(plus[[0, 2, 3, 4]], minus[[0, 2, 3, 4]], rtol=0, atol=1e-12)
            assert abs(plus[1] + minus[1]) < 1e-12
            estimates.append(plus)
        assert np.max(np.abs(estimates[-1][:4] - estimates[-2][:4])) < 1e-8
        x, y, time, hit_u, max_vprime = estimates[-1]
        result[name] = {"hit_lab_time": round(time, 9), "hit_u": round(hit_u, 9),
                        "screen_center_x": round(x, 9), "screen_separation": round(2*y, 9),
                        "width_over_input": round(2*y / cfg["entry_separation"], 9),
                        "largest_sampled_dv_du": round(max_vprime, 7)}
    # A conservative integral bound independent of the RK solution. All rays start at z=0,
    # with v(0)=0 and v'>=0, so a hit at z=-L implies u_hit >= sqrt(2)*L.
    u_floor = math.sqrt(2) * cfg["static_screen_distance"]
    strength = (cfg["quadrupole"] / cfg["born_infeld_scale"]) ** 2
    gain_floor = strength * .5 * (u_floor - .75) * envelope(.25) ** 2
    measured_gain = result["quadrupole"]["width_over_input"] - 1
    assert result["uniform"]["width_over_input"] == 1
    assert measured_gain > gain_floor > 2 * cfg["relative_spot_budget"]
    result["analytic_gain_lower_bound"] = round(gain_floor, 9)
    result["two_width_error_budget"] = 2 * cfg["relative_spot_budget"]
    result["same_fixed_axis_peak_Tuu"] = cfg["on_axis_field"] ** 2
    result["conventions"] = "tracer limit; static screen z=-L; each width read from a symmetric pair"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = run()
    path = HERE / "results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == output
    else:
        path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    digest = hashlib.sha256(json.dumps(output, sort_keys=True).encode()).hexdigest()[:12]
    print("2638 main PASS", digest)
