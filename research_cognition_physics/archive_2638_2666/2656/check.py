"""Read signed changes of two complete stores with finite arrays of static clocks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
PARAMS = json.loads((BASE / "inputs.json").read_text(encoding="utf-8"))


def read_shell(center, directions, weights, sources):
    inner, outer = PARAMS["radii"]
    def read(radius):
        clocks = center + radius * directions
        return sum(m * (weights @ (1 / np.linalg.norm(clocks - pos, axis=1))) for m, pos in sources)
    return read(inner) - read(outer)


def product_sphere():
    z, w = np.polynomial.legendre.leggauss(30)
    phi = 2 * np.pi * np.arange(80) / 80
    dx = np.sqrt(1 - z**2)[:, None] * np.cos(phi)
    dy = np.sqrt(1 - z**2)[:, None] * np.sin(phi)
    zz = np.broadcast_to(z[:, None], dx.shape)
    return np.stack([dx, dy, zz], axis=-1).reshape(-1, 3), np.repeat(w / 160, 80)


def angular_budget():
    error = 0.
    for radius in PARAMS["radii"]:
        s = PARAMS["source_radius"] / radius
        t = radius / PARAMS["nearest_outsider_min"]
        error += PARAMS["interior_trace_TV"] / radius * s**4 / (1 - s)
        error += PARAMS["exterior_trace_TV"] / PARAMS["nearest_outsider_min"] * t**4 / (1 - t)
    return error


def compute():
    parent = json.loads((BASE.parent / "2655" / "results.json").read_text(encoding="utf-8"))["runs"][-1]
    heat = 2 * parent["reset_heat_into_bath_over_Delta"]
    inner, outer = PARAMS["radii"]
    factor = 1 / inner - 1 / outer
    bath = np.array([0., 0., 0.])
    work = np.array([10., 0., 0.])
    sources = [(heat, bath + [0.04, -0.01, 0.08]), (-heat, work + [-0.08, 0.08, 0.02]),
               (0.32, bath + [0.11, 0.07, 0.01]), (-0.32, bath + [-0.12, 0.04, 0.01]),
               (0.9, np.array([4., 13., 2.])), (-0.9, np.array([4., 14., 2.]))]
    six = np.vstack([np.eye(3), -np.eye(3)])
    w6 = np.full(6, 1 / 6)
    angles, weights = product_sphere()
    predicted = heat * factor
    budget = angular_budget()
    arrays = {}
    for name, center, sign in (("bath", bath, 1), ("work_store", work, -1)):
        radii = np.array([np.linalg.norm(pos - center) for _, pos in sources])
        masses = np.array([m for m, _ in sources])
        interior = radii <= PARAMS["source_radius"]
        assert np.all(radii[~interior] >= PARAMS["nearest_outsider_min"])
        assert np.sum(abs(masses[interior])) <= PARAMS["interior_trace_TV"]
        assert np.sum(abs(masses[~interior])) <= PARAMS["exterior_trace_TV"]
        signal = read_shell(center, six, w6, sources)
        dense = read_shell(center, angles, weights, sources)
        assert abs(dense - sign * predicted) < 4e-13
        assert abs(signal - sign * predicted) <= budget
        arrays[name] = {"six_axis": round(float(signal), 10), "dense_sphere": round(float(dense), 10)}
    # A source outside both shells can copy one radial pair if the exterior inventory is unlimited.
    outside = np.array([9., 0., 0.])
    unit = read_shell(bath, six[:1], np.ones(1), [(1., outside)])
    fake = predicted / unit
    copied = read_shell(bath, six[:1], np.ones(1), [(fake, outside)])
    fake_six = read_shell(bath, six, w6, [(fake, outside)])
    assert abs(copied - predicted) < 1e-12
    error = budget + factor * PARAMS["unassigned_enclosed_energy"] + PARAMS["clock_and_stationarity_budget"]
    hist_interval = np.array(parent["shape_bin_heat_interval_with_tv"]) * 2 * factor
    low, high = hist_interval[0] - error, hist_interval[1] + error
    assert 0 < low < predicted < high
    si_scale = 6.67430e-11 * 1.602176634e-19 / 299792458.0**4
    return {"round": 2656, "heat_per_two_resets_Delta": round(heat, 10),
            "sphere_signal_per_gDelta_over_r0": round(predicted, 10), "two_stores": arrays,
            "six_axis_worst_case": round(budget, 10), "total_readout_budget": round(error, 10),
            "shell_signal_interval_from_shape_bins": [round(float(low), 10), round(float(high), 10)],
            "single_ray_competitor_exterior_change_Delta": round(float(fake), 10),
            "single_ray_competitor_six_axis": round(float(fake_six), 10),
            "rate_ratio_if_one_eV_one_m_and_Newton_strength": float(f"{si_scale * predicted:.6e}")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = compute()
    encoded = json.dumps(data, indent=2, sort_keys=True) + "\n"
    path = BASE / "results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != data:
            raise SystemExit("2656 replay differs")
    else:
        path.write_text(encoded, encoding="utf-8")
    print("2656 main", hashlib.sha256(encoded.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
