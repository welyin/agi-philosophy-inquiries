"""Screen-area holdout in a smooth, centered, trace-free electromagnetic lens."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def multiply(a, b):
    c = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            c[i + j] += x * y
    return c


def integrate(p):
    return [Fraction(0)] + [Fraction(x, j + 1) for j, x in enumerate(p)]


def curvature_weight(t):
    return (64 * t ** 3 * (1 - t) ** 3) ** 2


def transfer(strength, steps):
    def ode(t, z):
        q = strength * curvature_weight(t)
        return np.array([z[1], q * z[0], z[3], -q * z[2]])
    dt = 1 / steps
    z = np.array([1., 0., 1., 0.])
    for i in range(steps):
        t = i * dt
        a = ode(t, z)
        b = ode(t + dt / 2, z + dt * a / 2)
        c = ode(t + dt / 2, z + dt * b / 2)
        d = ode(t + dt, z + dt * c)
        z += dt * (a + 2 * b + 2 * c + d) / 6
    return z


def run():
    h = [0, 0, 0, 64, -192, 192, -64]
    pump_squared = multiply(h, h)
    prefix = integrate(pump_squared)
    coefficient = 2 * sum(integrate(integrate(multiply(prefix, prefix))))
    fluence = sum(integrate(pump_squared))
    assert coefficient > 0 and 0 < fluence < 1
    rows = []
    for strength in (.25, .5, 1.):
        coarse, fine = transfer(strength, 160), transfer(strength, 320)
        assert max(abs(coarse - fine)) < 2e-8
        defect = 1 - fine[0] * fine[2]
        assert defect > 0 and fine[0] > 1 > fine[2] > 0
        assert abs(defect / strength ** 2 - float(coefficient)) < 2e-5
        rows.append({"strength": strength, "area": round(float(1 - defect), 9),
                     "shear_half_difference": round(float((fine[0] - fine[2]) / 2), 9)})
    return {"normalized_pump_fluence": str(fluence), "leading_area_loss": str(coefficient),
            "screen": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = run()
    path = HERE / "independent_results.json"
    if args.check:
        assert report == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("2638 independent", hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()[:12])
