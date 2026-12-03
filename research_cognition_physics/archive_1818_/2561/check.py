"""Infer a held-out geometric enthalpy slope from one calibration and travel times."""
import argparse
import hashlib
import json
import math
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent


def geometry_material(phi):
    return 2 + 0.3 * phi + 0.35 * phi**2, 0.3 + 0.7 * phi, 0.7


def kinetic(x, quadratic, cubic):
    pressure = x + quadratic * x**2 + cubic * x**3
    slope = 1 + 2 * quadratic * x + 3 * cubic * x**2
    curvature = 2 * quadratic + 6 * cubic * x
    return pressure, slope, curvature


def expand_at(phi, x, quadratic, cubic):
    """On-shell flat FRW initial clocks for a shift-independent kinetic energy."""
    f, first_f, second_f = geometry_material(phi)
    pressure, slope, curvature = kinetic(x, quadratic, cubic)
    velocity = math.sqrt(2 * x)
    density = 2 * x * slope - pressure
    drag = 3 * first_f * velocity
    hubble = 2 * density / (drag + math.sqrt(drag**2 + 12 * f * density))
    inertia = slope + 2 * x * curvature
    radial_source = -2 * x * slope - second_f * velocity**2 + hubble * first_f * velocity
    scalar_source = -3 * hubble * slope * velocity + 6 * first_f * hubble**2
    determinant = 2 * f * inertia + 3 * first_f**2
    hubble_rate = (inertia * radial_source - first_f * scalar_source) / determinant
    acceleration = (3 * first_f * radial_source + 2 * f * scalar_source) / determinant
    assert math.isclose(3 * f * hubble**2 + 3 * hubble * first_f * velocity, density,
                        rel_tol=1e-12)
    assert abs(inertia * acceleration - 3 * first_f * hubble_rate - scalar_source) < 1e-12
    return hubble, hubble_rate, velocity, acceleration


def read_clock_slope(phi, clock):
    hubble, hubble_rate, velocity, acceleration = clock
    f, first_f, second_f = geometry_material(phi)
    return (-2 * f * hubble_rate - first_f * acceleration - second_f * velocity**2
            + hubble * first_f * velocity) / velocity**2


def ratio_window(envelopes):
    logs = [0.0, 0.0]
    for x_lo, x_hi, inverse_low, inverse_high in envelopes:
        weight = 0.5 * math.log(x_hi / x_lo)
        logs[0] += weight * (inverse_low - 1)
        logs[1] += weight * (inverse_high - 1)
    return [math.exp(bound) for bound in logs]


def difference_jet(x, x_history, strength):
    """First two X derivatives of strength times [X(X-X_history)]^3."""
    z = x * (x - x_history)
    dz = 2 * x - x_history
    return 3 * strength * z**2 * dz, strength * (6 * z * dz**2 + 6 * z**2)


def compute(settings):
    phi = settings["field_value"]
    start, end = settings["x_first"], settings["x_last"]
    quadratic, cubic = settings["quadratic_kinetic"], settings["cubic_kinetic"]
    f, first_f, _ = geometry_material(phi)
    mix = 1.5 * first_f**2 / f

    def inverse_square(x):
        _, slope, curvature = kinetic(x, quadratic, cubic)
        return 1 + 2 * x * curvature / (slope + mix)

    def clocks(x):
        return expand_at(phi, x, quadratic, cubic)

    original = read_clock_slope(phi, clocks(start))
    held_out = read_clock_slope(phi, clocks(end))
    intervals = []
    for count in settings["cells"]:
        edges = [start * (end / start)**(i / count) for i in range(count + 1)]
        error = settings["absolute_inverse_speed_squared_error"]
        envelopes = [(a, b, inverse_square(a) - error, inverse_square(b) + error)
                     for a, b in zip(edges, edges[1:])]
        low, high = ratio_window(envelopes)
        tolerance = settings["first_geometric_slope_error"]
        predicted = [(original + mix - tolerance) * low - mix,
                     (original + mix + tolerance) * high - mix]
        assert predicted[0] < held_out < predicted[1]
        intervals.append({"cells": count, "predicted_final_clock_slope": predicted})
    ratio = (held_out + mix) / (original + mix)
    wrongly_ignore_mixing = ratio * original
    assert not intervals[-1]["predicted_final_clock_slope"][0] <= wrongly_ignore_mixing <= intervals[-1]["predicted_final_clock_slope"][1]
    x_history = settings["curve_x"]
    strength = settings["counter_strength"]
    for indistinguishable in (0, x_history):
        assert difference_jet(indistinguishable, x_history, strength) == (0, 0)
    _, final_slope, final_curvature = kinetic(end, quadratic, cubic)
    shift_slope, shift_curvature = difference_jet(end, x_history, strength)
    altered = (final_slope + shift_slope + mix) / (
        final_slope + shift_slope + mix + 2 * end * (final_curvature + shift_curvature))
    assert 0 < altered < 1 / inverse_square(end) < 1
    return {"mixing_term": mix, "geometric_slope_start": original,
            "geometric_slope_held_out": held_out, "speed_ratio_integral_exp": ratio,
            "wrongly_ignore_mixing": wrongly_ignore_mixing, "intervals": intervals,
            "held_out_speed_squared": 1 / inverse_square(end),
            "single_history_competitor_speed_squared": altered}


def rounded(obj):
    if isinstance(obj, float):
        return round(obj, 9)
    if isinstance(obj, list):
        return [rounded(x) for x in obj]
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", "--verify", action="store_true")
    args = parser.parse_args()
    settings = json.loads((DIRECTORY / "inputs.json").read_text(encoding="utf-8"))
    data = (json.dumps(rounded(compute(settings)), indent=2, ensure_ascii=False) + "\n").encode()
    path = DIRECTORY / "results.json"
    if args.write:
        path.write_bytes(data)
    else:
        assert path.read_bytes() == data, "stored results differ"
    print(hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
