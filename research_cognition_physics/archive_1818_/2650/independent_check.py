"""First variation of a physical causal waist and the proper clock between its two tips."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
FILE = HERE / "independent_results.json"
NODES, WEIGHTS = np.polynomial.legendre.leggauss(36)


def integrate(f, low, high, *breaks):
    cuts = [low, *sorted(x for x in breaks if low < x < high), high]
    total = 0.0
    for a, b in zip(cuts, cuts[1:]):
        x = (a + b) / 2 + NODES * (b - a) / 2
        total += (b - a) * float(WEIGHTS @ f(x)) / 2
    return total


class RemoteMirror:
    def __init__(self, distance, velocity):
        self.d = distance
        self.v = velocity
        self.gamma = 1 / math.sqrt(1 - velocity ** 2)

    def field(self, t, rad, mu, moving):
        x = -self.d + rad * mu
        transverse = rad ** 2 * (1 - mu ** 2)
        distance = np.sqrt(x ** 2 + transverse)
        early = -self.d / distance
        if not moving:
            return early
        late = -self.d / np.sqrt((self.gamma * (x - self.v * t)) ** 2 + transverse)
        return np.where(t >= distance, late, early)

    def sphere(self, t, a, moving, f, low=-1.0, high=1.0):
        mu_front = (self.d ** 2 + a ** 2 - t ** 2) / (2 * self.d * a)
        return integrate(lambda m: f(self.field(t, a, m, moving)),
                         low, high, mu_front) / (high - low)

    def clock(self, t, a, moving, f):
        return integrate(lambda s: f(self.field(s, 0, 0, moving) + 0 * s),
                         t - a, t + a, self.d) / (2 * a)

    def waist(self, t, a, k, moving):
        angular = self.sphere(t, a, moving, lambda f: np.exp(2 * k * f))
        clock = self.clock(t, a, moving, lambda f: np.exp(k * f))
        return 4 * np.pi * a ** 2 * angular, 2 * a * clock

    def fixed_clock_area(self, t, duration, k, moving):
        lo, hi = duration / 3, duration
        for _ in range(45):
            mid = (lo + hi) / 2
            proper = 2 * mid * self.clock(t, mid, moving, lambda f: np.exp(k * f))
            if proper < duration:
                lo = mid
            else:
                hi = mid
        area, proper = self.waist(t, (lo + hi) / 2, k, moving)
        assert abs(proper - duration) < 2e-12
        return area


def material(a, b):
    # Unit flat density for the ball. The shell has the identical total source.
    q = b ** 3 / 3
    exterior = -q / a
    center_ball, center_shell = -b ** 2 / 2, -q / b
    ball = 2 * (exterior - center_ball)
    shell = 2 * (exterior - center_shell)
    bulk_kernel = integrate(lambda r: 2 * r * (a - r) / a, 0, b)
    shell_kernel = 2 * q * (a - b) / (a * b)
    assert np.isclose(ball, bulk_kernel) and np.isclose(shell, shell_kernel)
    return {"same_waist_potential": exterior, "ball": ball, "shell": shell,
            "ratio": ball / shell}


def calculate():
    r, a = 4.0, 0.5
    model = RemoteMirror(r, 0.6)
    identity = lambda f: f
    avg = model.sphere(r, a, True, identity) - model.sphere(r, a, False, identity)
    center = model.clock(r, a, True, identity) - model.clock(r, a, False, identity)
    assert abs(avg - center) < 1e-12
    caps = []
    for low, high in ((0.25, 0.75), (-0.75, -0.25)):
        caps.append(2 * (model.sphere(r, a, True, identity, low, high)
                         - model.sphere(r, a, False, identity, low, high)))

    def measurements(k):
        am, tm = model.waist(r, a, k, True)
        ast, tst = model.waist(r, a, k, False)
        ratio = (am / tm ** 2) / (ast / tst ** 2)
        fixed_time = (model.fixed_clock_area(r, 2 * a, k, True)
                      / model.fixed_clock_area(r, 2 * a, k, False))
        return np.array([am / ast, tm / tst, ratio, fixed_time])

    k = 1e-4
    differences = (measurements(k) - measurements(-k)) / (2 * k)
    assert np.allclose(differences, [2 * avg, center, 0, 0], atol=1e-8)
    source = material(a, a / 2)
    return {"round": 2650, "mirror_speed": model.v, "source_to_clock": r, "half_window": a,
            "waist_mean_difference": round(avg, 10), "clock_mean_difference": round(center, 10),
            "fixed_tips_raw_area_response": round(2 * avg, 10),
            "fixed_tips_area_over_proper_time_squared_response": 0,
            "fixed_proper_duration_reselected_area_response": 0,
            "two_cap_relative_area_responses": np.round(caps, 10).tolist(),
            "local_full_source": {k: round(v, 10) for k, v in source.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opt = parser.parse_args()
    result = calculate()
    raw = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    if opt.check:
        assert json.loads(FILE.read_text(encoding="utf-8")) == result
    else:
        FILE.write_bytes(raw)
    print("2650 independent", hashlib.sha256(raw).hexdigest()[:12])
