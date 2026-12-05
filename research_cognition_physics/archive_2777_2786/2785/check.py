"""Trace the actual material through a moving control surface in the three former deliveries."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def run():
    cfg = load(HERE / "inputs.json")
    previous = load(HERE.parent / "2781" / "inputs.json")
    ports = load(HERE.parent / "2777" / "inputs.json")["relation_docks"]
    length = math.dist(*ports)
    c = previous["null_speed"]
    target = previous["receiver_rest_energy"]
    p0 = previous["incoming_momentum"]
    e0 = (previous["body_mass"] * c**2
          + previous["clock_omega"] * previous["incoming_action"])
    initial_energy = math.hypot(c * p0, e0)
    b, w, end, observer = (cfg[k] for k in ("boundary_initial_position", "boundary_velocity",
                                           "after_time", "observer_velocity"))
    gamma = 1 / math.sqrt(1 - (observer / c)**2)
    transform = gamma * np.array([[1, -observer], [-observer / c**2, 1]])
    rows = []
    for trial in previous["trials"]:
        packet = trial["packet_energy"]
        sign = trial["direction"]
        incoming = np.array([initial_energy + packet, p0 + sign * packet / c])
        outgoing = incoming + [target, 0]
        cargo_speed = c**2 * incoming[1] / incoming[0]
        final_speed = c**2 * outgoing[1] / outgoing[0]
        arrival = length / cargo_speed
        enter = b / (cargo_speed - w)
        leave = (length - b - final_speed * arrival) / (w - final_speed)
        source_speed = -sign * c * packet / (previous["emitter_rest_energy"] - packet)
        assert abs(source_speed) < w and 2 * cfg["source_distance_from_first_port"] < b
        assert 0 < enter < arrival < leave < end
        # Intersections with the same world surface in the observer coordinates.
        moving_w = (w - observer) / (1 - w * observer / c**2)
        moving_offset = b / (gamma * (1 - w * observer / c**2))
        residuals = []
        for t in (enter, leave):
            x = b + w*t
            x_new = gamma * (x - observer*t)
            t_new = gamma * (t - observer*x/c**2)
            residuals.append(x_new - (moving_offset + moving_w*t_new))
        assert max(map(abs, residuals)) < 1e-12
        assert np.allclose(incoming - outgoing, [-target, 0])
        assert np.allclose(transform @ incoming - transform @ outgoing,
                           transform @ np.array([-target, 0]))
        rows.append({"trial": trial["name"], "enter": enter, "capture": arrival, "leave": leave,
                     "in_E_p": incoming.tolist(), "out_E_p": outgoing.tolist(),
                     "boosted_in_E_p": (transform @ incoming).tolist(),
                     "boosted_out_E_p": (transform @ outgoing).tolist()})
    return {"rows": rows, "signed_E_p": [-target, 0],
            "boosted_signed_E_p": (transform @ np.array([-target, 0])).tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    result = run()
    dest = HERE / "results.json"
    if parser.parse_args().write:
        dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    else:
        saved = load(dest)
        assert len(saved["rows"]) == len(result["rows"])
        for a, b in zip(saved["rows"], result["rows"]):
            for key in b:
                if key == "trial":
                    assert a[key] == b[key]
                else:
                    np.testing.assert_allclose(a[key], b[key], atol=1e-11)
        for key in ("signed_E_p", "boosted_signed_E_p"):
            np.testing.assert_allclose(saved[key], result[key], atol=1e-11)
    print("2785: three previously registered reaction histories with the same moving boundary")
