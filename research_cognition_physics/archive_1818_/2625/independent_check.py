"""Check the timed mechanical receipts of the same five settled carriers."""

import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path


def cross(position, impulse):
    return position[0] * impulse[1] - position[1] * impulse[0]


def tour(width, height, rest_energy, reverse, offsets):
    corners = [(0, 0), (width, 0), (width, height), (0, height), (0, 0)]
    if reverse:
        corners.reverse()
    speed, gamma = F(3, 5), F(5, 4)  # c=1
    magnitude = gamma * rest_energy * speed
    flights = []
    arrival_times = [F(0)]
    for start, finish in zip(corners, corners[1:]):
        dx, dy = finish[0] - start[0], finish[1] - start[1]
        length = abs(dx) + abs(dy)
        flights.append((magnitude * dx / length, magnitude * dy / length))
        arrival_times.append(arrival_times[-1] + length / speed)
    impulses = []
    moment = F(0)
    for i, (position, time) in enumerate(zip(corners, arrival_times)):
        incoming = flights[i - 1] if i else (0, 0)
        outgoing = flights[i] if i < len(flights) else (0, 0)
        kick = tuple(incoming[j] - outgoing[j] for j in range(2))
        angular_kick = cross(position, kick)
        impulses.append((position, kick, angular_kick))
        moment += (time + offsets.get(position, 0)) * angular_kick
    assert all(sum(row[1][axis] for row in impulses) == 0 for axis in (0, 1))
    assert sum(row[2] for row in impulses) == 0
    return moment, impulses, arrival_times[-1]


def read_both(width, height, rest_energy):
    # Deliberately independent local offsets. The origin has zero torque.
    offsets = {(width, 0): F(17, 4), (width, height): -F(9), (0, height): F(5, 8)}
    forward, pushes, duration = tour(width, height, rest_energy, False, offsets)
    reverse, pulls, reverse_duration = tour(width, height, rest_energy, True, offsets)
    assert duration == reverse_duration
    assert sorted(pushes[1:-1]) == sorted(pulls[1:-1])
    measured = (forward - reverse) / 2
    assert measured == 2 * width * height * F(5, 4) * rest_energy
    return {
        "even_clock_bias": (forward + reverse) / 2,
        "paired_readout": measured,
        "duration_per_pass": duration,
        "sum_abs_torque_impulse": sum(abs(row[2]) for row in pushes),
    }


def calculate():
    mass_before = F(500)
    q = F(5)
    square = read_both(2, 2, mass_before)
    square_after = read_both(2, 2, mass_before + q)
    rectangle = read_both(3, 1, mass_before)
    rectangle_after = read_both(3, 1, mass_before + q)
    signal = square_after["paired_readout"] - square["paired_readout"]
    third = rectangle_after["paired_readout"] - rectangle["paired_readout"]
    negative = square["paired_readout"] - square_after["paired_readout"]
    joint_before = read_both(2, 2, mass_before + 105)
    joint_after = read_both(2, 2, mass_before + q + 105 - q)
    c_bundle = joint_after["paired_readout"] - joint_before["paired_readout"]
    drift = F(1, 1000)
    bound = drift * (square["sum_abs_torque_impulse"]
                     + square_after["sum_abs_torque_impulse"]) / 2
    t, s = F(2, 7), F(1, 14)
    rate_positive, rate_negative = 5 * t**6, 5 * s**6
    assert (signal, negative, third, c_bundle) == (50, -50, F(75, 2), 0)
    assert rate_positive / rate_negative == 4096
    assert bound == F(603, 400)
    return {
        "units": "c=Delta=1; shortest specified length is one unit",
        "old_bank_mean_yield_at_five_open_channels": {
            "positive_probability": rate_positive,
            "negative_probability": rate_negative,
            "zero_probability": 1 - rate_positive - rate_negative,
            "mean_heat": q * (rate_positive - rate_negative),
            "mean_square_signal": signal * (rate_positive - rate_negative),
        },
        "gamma": F(5, 4),
        "square_before": square,
        "square_after": square_after,
        "rectangle_before": rectangle,
        "rectangle_after": rectangle_after,
        "square_positive_negative_null": [signal, negative, 0],
        "rectangle_positive": third,
        "heldout_ratio": third / signal,
        "source_plus_bank_signal": c_bundle,
        "temporary_extra_launch_kinetic_energy": q / 4,
        "paired_local_clock_drift_bound": {"drift": drift, "error": bound},
    }


def encode(value):
    if isinstance(value, F):
        return str(value)
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), ensure_ascii=False, sort_keys=True, indent=2,
                       default=encode) + "\n").encode("utf-8")
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("stored results differ")
    else:
        path.write_bytes(data)
    print("2625 independent", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
