"""Exact one-period quadrature for two physical, labelled-pair protocols."""

from fractions import Fraction as F
from hashlib import sha256
from math import log
import json
from pathlib import Path
import sys

import numpy as np


PERIOD = 12
WALLS = {"A": (0, 1, 2, 3, 7, 10), "B": (0, 1, 2, 4, 5, 7)}


def inside(x, walls):
    return sum(w <= x % PERIOD for w in walls) % 2


def crossing_law(walls, displacement):
    """Integrate over the physical starting point, including all zeroes."""
    cuts = sorted({F(0), F(PERIOD), *walls, *((w - displacement) % PERIOD for w in walls)})
    law = [F(0)] * (len(walls) + 1)
    for lo, hi in zip(cuts, cuts[1:]):
        x = F(lo + hi) / 2
        n = sum(0 < (w - x) % PERIOD <= displacement for w in walls)
        assert n % 2 == inside(x, walls) ^ inside(x + displacement, walls)
        law[n] += F(hi - lo) / PERIOD
    assert sum(law) == 1
    return law


def sum_laws(left, right):
    return [(a + b) / 2 for a, b in zip(left, right)]


def direction_average(walls, d):
    # With uniform solid angle, |u_z| is uniform on [0,1].
    # The law is affine between integer displacement knots.
    out = [F(0)] * (len(walls) + 1)
    for j in range(d):
        slab = sum_laws(crossing_law(walls, F(j)), crossing_law(walls, F(j + 1)))
        assert slab == crossing_law(walls, F(2 * j + 1, 2))
        out = [value + part / d for value, part in zip(out, slab)]
    return out


def analyze(walls):
    ordered_separations = [sum((a - b) % PERIOD == j for a in walls for b in walls)
                           for j in range(PERIOD)]
    volume = sum(inside(j + F(1, 2), walls) for j in range(PERIOD))
    law = direction_average(walls, 3)
    mean = sum(i * p for i, p in enumerate(law))
    square = sum(i * i * p for i, p in enumerate(law))
    odd = sum(law[1::2])
    assert not any(law[4:])
    assert odd == mean - (square - mean) + 4 * law[3]
    return {"wall_positions": list(walls), "volume_per_transverse_area": volume,
            "area_per_transverse_area": len(walls), "directed_position_differences": ordered_separations,
            "n0_to_n3": [str(p) for p in law[:4]], "mean_crossings": str(mean),
            "variance_crossings": str(square - mean ** 2), "probability_split": str(odd)}


def calorimeter():
    # Order (interior daughter, exterior partner, fresh probe).
    r, q = 1 / 4, 1 / 10
    psi = np.array([np.sqrt(1 - r), 0, 0, -1j * np.sqrt(r)])
    pair = np.outer(psi, psi.conj())
    probe = np.diag([1 - q, q])
    joint = np.kron(pair, probe)
    swap = np.eye(8).reshape(2, 2, 2, 8).transpose(2, 1, 0, 3).reshape(8, 8)
    n_inside_probe = np.diag([inside_bit + meter_bit for inside_bit in range(2)
                              for partner_bit in range(2) for meter_bit in range(2)])
    assert np.array_equal(swap @ n_inside_probe, n_inside_probe @ swap)
    output = (swap @ joint @ swap.T).reshape([2] * 6)
    # In subsystem order (meter, outside), the original pair is exactly transferred.
    remainder = np.trace(output, axis1=0, axis2=3).transpose(1, 0, 3, 2).reshape(4, 4)
    assert np.allclose(remainder, pair, rtol=0, atol=1e-14)
    transition = np.abs(swap) ** 2 * joint.diagonal().real[None, :]
    levels = np.arange(8) % 2
    changes = levels[:, None] - levels[None, :]
    pmf = [transition[changes == k].sum() for k in (1, -1, 0)]
    assert np.allclose(pmf, [9 / 40, 3 / 40, 28 / 40], rtol=0, atol=1e-14)
    return {"max_partner_state_recovery_error": float(np.max(np.abs(remainder - pair))),
            "conditional_probe_raised_probability": float(pmf[0])}


def run():
    data = {name: analyze(walls) for name, walls in WALLS.items()}
    a, b = data.values()
    for key in ("volume_per_transverse_area", "area_per_transverse_area",
                "directed_position_differences", "mean_crossings", "variance_crossings"):
        assert a[key] == b[key]
    p_a, p_b = (F(item["probability_split"]) for item in (a, b))
    assert (p_a, p_b) == (F(4, 9), F(7, 18))
    assert F(a["n0_to_n3"][3]) - F(b["n0_to_n3"][3]) == F(1, 72)
    heat = calorimeter()
    r, q = F(1, 4), F(1, 10)
    for item in data.values():
        p = F(item["probability_split"])
        plus, minus = p * r * (1 - q), p * (1 - r) * q
        item["probe_raised_lowered_unchanged_per_start"] = [str(v) for v in (plus, minus, 1 - plus - minus)]
        item["mean_probe_heat_over_gap_per_start"] = str(plus - minus)
    h = -0.25 * log(0.25) - 0.75 * log(0.75)
    return {"period": PERIOD, "separation": 3, "full_solid_angle": True, "layers": data,
            "cut_entropy_contrast_nat_per_material_pair": round(float(p_a - p_b) * h, 12),
            "mean_probe_heat_contrast_over_gap": str((p_a - p_b) * (r - q)),
            "meter_checks": {key: round(x, 13) for key, x in heat.items()}}


if __name__ == "__main__":
    payload = (json.dumps(run(), sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
    dest = Path(__file__).with_name("independent_results.json")
    if sys.argv[1:] == ["--check"]:
        if dest.read_bytes() != payload:
            raise SystemExit("saved independent result differs")
    elif sys.argv[1:]:
        raise SystemExit("use --check or no argument")
    else:
        with dest.open("xb") as output_file:
            output_file.write(payload)
    print(sha256(payload).hexdigest()[:12])
