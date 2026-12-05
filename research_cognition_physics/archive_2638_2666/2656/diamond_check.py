"""Propagate two fixed proper-time diamonds and integrate their actual waist area."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def area_ratio(radius, scale, center, sources, angles, weights):
    def lapse(points):
        return -scale * sum(energy / np.linalg.norm(points - pos, axis=-1) for energy, pos in sources)
    central = lapse(center)
    # The two proper time intervals are fixed before comparing preparations.
    waist_radius = radius * np.exp(-central)
    stations = center + waist_radius * angles
    return np.exp(-2 * central) * (weights @ np.exp(2 * lapse(stations)))


def compute():
    parent = json.loads((BASE.parent / "2655" / "results.json").read_text(encoding="utf-8"))
    heat = 2 * parent["runs"][-1]["reset_heat_into_bath_over_Delta"]
    radii = [1., 2.]
    # A separate non-spherical fixture. The center has its own empty clock port.
    center = np.zeros(3)
    sources = [(heat, np.array([0.10, 0., 0.])), (0.3, np.array([0., 0.09, 0.])),
               (-0.3, np.array([0., 0., 0.12])), (-heat, np.array([12., 0., 1.]))]
    z, wz = np.polynomial.legendre.leggauss(32)
    phi = np.arange(100) * (2 * np.pi / 100)
    x = np.sqrt(1 - z**2)[:, None] * np.cos(phi)
    y = np.sqrt(1 - z**2)[:, None] * np.sin(phi)
    angles = np.stack([x, y, np.broadcast_to(z[:, None], x.shape)], axis=-1).reshape(-1, 3)
    weights = np.repeat(wz / 200, 100)
    exact = heat * (1 / radii[0] - 1 / radii[1])
    rows = []
    for epsilon in [1e-3, 5e-4, 2.5e-4]:
        areas = [[area_ratio(r, s, center, sources, angles, weights) for r in radii]
                 for s in (epsilon, -epsilon)]
        slope = -((areas[0][0] - areas[0][1]) - (areas[1][0] - areas[1][1])) / (4 * epsilon)
        rows.append({"scale": epsilon, "positive_area_ratios": [round(float(a), 12) for a in areas[0]],
                     "symmetric_area_slope": round(float(slope), 10), "abs_error": round(float(abs(slope - exact)), 10)})
    assert rows[-1]["abs_error"] < 0.00002
    assert rows[0]["abs_error"] > 12 * rows[-1]["abs_error"]
    return {"round": 2656, "linear_prediction": round(exact, 10), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    mode = parser.parse_args()
    result = compute()
    encoded = json.dumps(result, sort_keys=True, indent=2) + "\n"
    target = BASE / "diamond_results.json"
    if mode.check:
        if json.loads(target.read_text(encoding="utf-8")) != result:
            raise SystemExit("2656 diamond replay differs")
    else:
        target.write_text(encoded, encoding="utf-8")
    print("2656 diamond", hashlib.sha256(encoded.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
