"""First-order tidal and echo measurements of a conserved circular string."""
import argparse
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def metric(t, z):
    # Dimensionless R0=1. The returned perturbations are divided by GE/R0.
    lo, hi = -1.4, 1.4
    def arrival(q):
        return q + np.hypot(np.cos(q), z)
    if not arrival(lo) < t < arrival(hi):
        raise ValueError("Retarded times must belong to the smooth pre-collapse branch.")
    for _ in range(52):
        mid = (lo + hi) / 2
        if arrival(mid) < t:
            lo = mid
        else:
            hi = mid
    q = (lo + hi) / 2
    radius, speed = np.cos(q), -np.sin(q)
    den = np.hypot(radius, z) + radius * speed
    return 4 * speed**2 / den, 4 * radius**2 / den


def second(fun, x, h):
    return (-fun(x + 2*h) + 16*fun(x+h) - 30*fun(x)
            + 16*fun(x-h) - fun(x-2*h)) / (12*h*h)


def curvature(t, z, h):
    return -0.5 * (second(lambda zz: metric(t, zz)[0], z, h)
                   + second(lambda tt: metric(tt, z)[1], t, h))


def echo_curvature(zmid, d, eta, order, h):
    points, weights = np.polynomial.legendre.leggauss(order)
    emission = np.hypot(1, zmid) - d
    value = 0.
    for node, wx in zip(points, weights):
        x = d * (1 + node)/2
        z = zmid - d/2 + x
        for ny, wy in zip(points, weights):
            y = eta * (1 + ny)/2
            for sign in (-1, 1):
                for ray in (x, 2*d-x):
                    value += wx * wy * (1-y/eta) * curvature(emission+ray+sign*y, z, h)/8
    return value


def run(config):
    rows = []
    for z in config["axis_heights_over_R0"]:
        exact = -4 / np.hypot(1, z)**3
        measured = curvature(np.hypot(1, z), z, .001)
        d, eta = config["arm_over_R0"], config["pulse_spacing_over_R0"]
        coarse = echo_curvature(z, d, eta, 4, .002)
        fine = echo_curvature(z, d, eta, 6, .001)
        assert abs(exact-measured) < 2e-7 and abs(coarse-fine) < 3e-7
        assert fine < 0 and abs(fine-exact) > 1e-5
        rows.append(dict(z=z, point_curvature=round(exact,8),
                         numerical_point=round(measured,7), finite_echo_curvature=round(fine,7),
                         normalized_echo_second_difference=round(-2*d*eta**2*fine,10)))
    return dict(units="R0=1; curvature in GE/R0^3; echo differences in GE",
                checks="5-point partial derivatives, retarded roots, two split-window quadratures", rows=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    opts = ap.parse_args()
    result = run(json.loads((BASE/"inputs.json").read_text(encoding="utf8")))
    path = BASE/"results.json"
    if opts.check:
        saved = json.loads(path.read_text(encoding="utf8"))
        for before, after in zip(saved["rows"], result["rows"], strict=True):
            for k in after:
                assert abs(after[k]-before[k]) < 2e-7
        assert result["units"] == saved["units"] and result["checks"] == saved["checks"]
    else:
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    print(json.dumps(result, ensure_ascii=False))
