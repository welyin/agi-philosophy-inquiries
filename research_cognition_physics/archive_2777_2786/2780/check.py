"""Check moving receivers, late choice and return pulses in the finite inertial menu."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def four_velocity(v):
    return np.r_[1.0, v] / math.sqrt(1 - np.dot(v, v))


def boost(b):
    gamma = four_velocity(b)[0]
    matrix = np.eye(4)
    matrix[0, 0] = gamma
    matrix[0, 1:] = matrix[1:, 0] = gamma * b
    matrix[1:, 1:] += gamma**2 / (1.0 + gamma) * np.outer(b, b)
    return matrix


def meeting(start, observer, speed):
    # All positions here are x/c0. Solve the future outgoing cone with coordinate
    # speed 'speed' in this chart against the receiver line, including clock offset.
    anchor, motion = observer
    v = motion[1:] / motion[0]
    displacement = anchor[1:] + (start[0] - anchor[0]) * v - start[1:]
    a = speed**2 - np.dot(v, v)
    b = np.dot(v, displacement)
    delay = (b + math.sqrt(b*b + a*np.dot(displacement, displacement))) / a
    return anchor + motion * ((start[0] + delay - anchor[0]) / motion[0])


def run():
    folder = Path(__file__).resolve().parent
    task = json.loads((folder / "inputs.json").read_text(encoding="utf-8"))
    fixture = json.loads((folder / task["fixture"]).read_text(encoding="utf-8"))
    c = task["c0"]
    matrix = boost(np.array(task["active_boost_in_units_of_c0"]))
    inverse = boost(-np.array(task["active_boost_in_units_of_c0"]))
    sender = four_velocity(np.zeros(3))
    event = sender * task["release_time"]
    rows = []
    for i, address in enumerate(fixture["relation_docks"]):
        anchor = np.r_[0, np.array(address)/c]
        recv = four_velocity(np.array(task["receiver_velocities_in_units_of_c0"][i]))
        hit = meeting(event, (anchor, recv), task["massive_speed_fraction"])
        tangent = hit - event
        parcel = four_velocity(tangent[1:]/tangent[0])
        rest_wait = task["rest_processing_times"][i]
        accepted = hit + recv * rest_wait
        ack = meeting(accepted, (np.zeros(4), sender), 1.0)
        # Physically rebuild the transformed lines; solve their intersection again.
        moving_event = matrix @ event
        moving_anchor = matrix @ anchor
        moving_recv = matrix @ recv
        moving_parcel = matrix @ parcel
        basis = np.column_stack((moving_parcel, -moving_recv))
        parcel_time, recv_time = np.linalg.lstsq(basis, moving_anchor-moving_event, rcond=None)[0]
        moving_hit = moving_event + parcel_time * moving_parcel
        assert np.allclose(moving_hit, moving_anchor + recv_time * moving_recv)
        moving_accepted = moving_hit + moving_recv * rest_wait
        moving_ack = meeting(moving_accepted, (np.zeros(4), matrix @ sender), 1.0)
        for first, second in [(hit, moving_hit), (accepted, moving_accepted), (ack, moving_ack)]:
            assert np.allclose(inverse @ second, first)
        receiver_reading = recv_time + rest_wait
        assert receiver_reading < task["receiver_clock_deadlines"][i]
        # A lab-clock gate declares completion after a coordinate delay in the new frame.
        wrong_proper_dwell = rest_wait / moving_recv[0]
        deficit = rest_wait - wrong_proper_dwell
        assert deficit > task["wrong_clock_tolerance"]
        rows.append({
            "branch_probability": task["late_choice_probabilities"][i],
            "meeting_lab_time": round(float(hit[0]), 10),
            "receiver_clock_at_commit": round(float(receiver_reading), 10),
            "source_clock_at_ack": round(float(ack[0]), 10),
            "lab_gated_wrong_proper_dwell_deficit": round(float(deficit), 10),
        })
    assert abs(sum(row["branch_probability"] for row in rows)-1) < 1e-12
    return {"round": 2780, "c0": c, "branches": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    target = Path(__file__).with_name("results.json")
    if args.write:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.check and json.loads(target.read_text(encoding="utf-8")) != result:
        raise SystemExit("saved moving-delivery table differs")
    print(json.dumps(result, indent=2))
