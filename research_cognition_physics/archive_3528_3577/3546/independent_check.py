"""Two spinful rods in an open box. Compare wall flux and collision density."""
import argparse
import json
import math
from pathlib import Path
import numpy as np


def bethe_root(n, length, c):
    lo, hi = n * math.pi / length, (n + 1) * math.pi / length
    for _ in range(56):
        k = (lo + hi) / 2
        if k * length < math.pi * n + 2 * math.atan2(c, k):
            lo = k
        else:
            hi = k
    return (lo + hi) / 2


def singlet(pair, length, c):
    n, m = pair
    z = [bethe_root(m + n, length, c), bethe_root(m - n, length, c)]
    den = [length + 2 * c / (k * k + c * c) for k in z]
    energy = sum(k * k for k in z) / 4
    pressure = sum(k * k / (2 * d) for k, d in zip(z, den))
    contact = sum(k * k / ((k * k + c * c) * d) for k, d in zip(z, den))
    assert abs(2 * energy - length * pressure - c * contact) < 1e-11
    return energy, pressure, contact, z


def triplet(pair, length):
    energy = sum(n * n for n in pair) * math.pi ** 2 / (2 * length ** 2)
    return energy, 2 * energy / length, 0


def flux_check(pair, length, c):
    n, m = pair
    e, pressure, contact, (z_sum, z_diff) = singlet(pair, length, c)
    k, h = (z_sum - z_diff) / 2, (z_sum + z_diff) / 2
    parity = (-1) ** (n + m)
    x, w = np.polynomial.legendre.leggauss(52)
    nodes, weights = (x + 1) / 2, w / 2
    y = length * nodes[:, None]
    u = y * nodes[None, :]

    def wave(x1, x2):
        return (np.sin(k * x1) * np.sin(h * (length - x2))
                + parity * np.sin(h * x1) * np.sin(k * (length - x2)))

    norm = length * np.sum(weights[:, None] * weights[None, :] * y * wave(u, y) ** 2)
    r = length * nodes
    wall = -h * np.sin(k * r) - parity * k * np.sin(h * r)
    by_flux = (length / (2 * norm)) * np.dot(weights, wall * wall)
    by_face = (length / (2 * norm)) * np.dot(weights, wave(r, r) ** 2)
    derivative = (-h * np.sin(k*r) * np.cos(h*(length-r))
                  - k * np.cos(k*r) * np.sin(h*(length-r))
                  - parity * k * np.sin(h*r) * np.cos(k*(length-r))
                  - parity * h * np.cos(h*r) * np.sin(k*(length-r)))
    assert np.max(np.abs(derivative - c * wave(r, r))) < 1e-12
    assert max(abs(pressure - by_flux), abs(contact - by_face)) < 2e-13
    return {"energy": e, "wall_flux": by_flux, "collision_density": by_face}


def canonical(length, c, temperature, cutoff):
    sing = [singlet((a, b), length, c)[:3]
            for b in range(1, cutoff + 1) for a in range(1, b + 1)]
    trip = [triplet((a, b), length)
            for b in range(2, cutoff + 1) for a in range(1, b)]
    answer = {}
    for label, levels in [("one_up_one_down", sing + trip), ("polarized", trip)]:
        e, force, contact = np.array(levels).T
        prob = np.exp(-(e - e.min()) / temperature)
        prob /= prob.sum()
        answer[label] = {"pressure": prob @ force, "contact_dF_dc": prob @ contact,
                         "mean_energy": prob @ e}
    return answer


def calculate():
    box, rod, c, temp = 5., .35, 1., .45
    data = {}
    for label, removed in [("walls_locate_centers", rod), ("hard_caps_locate_rod_tips", 2*rod),
                           ("point_control", 0.)]:
        length = box - removed
        levels = {str(pair): flux_check(pair, length, c) for pair in [(1, 1), (1, 2), (2, 2)]}
        therm = canonical(length, c, temp, 16)
        check = canonical(length, c, temp, 12)
        for sector in therm:
            for key in therm[sector]:
                assert abs(therm[sector][key] - check[sector][key]) < 2e-13
        e, p, _ = triplet((1, 2), length)
        data[label] = {"available_length": length, "singlet_levels": levels,
                       "triplet_ground": {"energy": e, "pressure": p, "contact": 0.},
                       "finite_T": therm}
    return {"sample": {"center_or_tip_box": box, "a": rod, "c": c, "T": temp,
                       "units": "hbar=m=k_B=1"}, "wall_models": data}


def tidy(obj):
    if isinstance(obj, dict):
        return {k: tidy(v) for k, v in obj.items()}
    if isinstance(obj, float):
        return float(f"{obj:.11g}")
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    table = tidy(calculate())
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != table:
            raise SystemExit("3546 independent results mismatch")
        print("3546 independent OK")
    else:
        path.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
