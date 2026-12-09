"""Bound every direction of charged transport and compare a registered SI identification."""
import argparse
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "independent_inputs.json").read_bytes())
interval = runpy.run_path(str(HERE / CFG["box"]))
Box, down, up = (interval[key] for key in ("Box", "down", "up"))


def interval_speed(grid_indices, width, m):
    # x_i = 1-cos(k_i), with dyadic endpoints. sin^2 k_i = 1-(1-x_i)^2.
    x = [Box(col * width, (col + 1) * width) for col in grid_indices.T]
    cosines = [1 - coord for coord in x]
    sine_squared = [1 - cosine.sq() for cosine in cosines]
    s = sum(sine_squared)
    a = 2 * sum(x)
    d = 4 * m
    separation = d.sq() - m.sq()
    disc = (separation - s).sq() + 4 * a * ((d - m).sq() + s)
    # If s <= separation/2 use the first square, else a >= s and use the second term.
    disc_floor = min((separation * .5).sq().lo, (2 * separation * (d - m).sq()).lo)
    disc = Box(np.maximum(disc.lo, disc_floor), disc.hi)
    trace = m.sq() + d.sq() + s + 2 * a
    det = (m * d + a).sq() + d.sq() * s
    lam = 2 * det / (trace + disc.sqrt())
    lam = Box(np.maximum(lam.lo, m.sq().lo), lam.hi)
    prefactor = 2 * (m * d + a - lam)
    directional = d.sq() - lam
    numerator = sum(
        sn * (prefactor + directional * cs).sq()
        for sn, cs in zip(sine_squared, cosines)
    )
    return (numerator / (lam * disc)).hi


def cover(num, den, ceiling):
    m = Box(num) / Box(den)
    grid = np.array(list(itertools.combinations_with_replacement(range(8), 3)), dtype=int)
    children = np.array(list(itertools.product(range(2), repeat=3)))
    width = .25
    accepted_upper, total = 0., 0
    counts = []
    while len(grid):
        upper = interval_speed(grid, width, m)
        good = upper < down(ceiling * ceiling)
        counts.append([len(grid), int(sum(good))])
        total += len(grid)
        if np.any(good):
            accepted_upper = max(accepted_upper, float(max(upper[good])))
        grid = (2 * grid[~good, None, :] + children).reshape(-1, 3)
        # Axis permutations preserve |v|, so cover the ordered simplex including all its faces.
        grid = grid[(grid[:, 0] <= grid[:, 1]) & (grid[:, 1] <= grid[:, 2])]
        width *= .5
        assert len(counts) <= 18
    return {"mass_fraction": [num, den], "boxes_evaluated": total,
            "boxes_seen_and_accepted_by_level": counts,
            "max_interval_velocity_upper": float(up(math.sqrt(accepted_upper)))}


def independent_band(k, m):
    # Smaller eigenvalue of the squared two-sector Hamiltonian.
    s = np.dot(np.sin(k), np.sin(k))
    a = 2 * sum(1 - np.cos(k))
    d = 4 * m
    off_diagonal = math.sqrt(a * ((d - m)**2 + s))
    vec = [[m*m + s + a, off_diagonal], [off_diagonal, d*d + a]]
    return math.sqrt(np.linalg.eigvalsh(vec)[0])


def run():
    matter = json.loads((HERE / CFG["matter"]).read_bytes())
    assert (matter["active_hopping"], matter["relay_arm"], matter["inverted_parallel_exchanges"]) == (1, 1, 4)
    loaded = json.loads((HERE / CFG["loaded"]).read_bytes())
    photon = math.sqrt(loaded["loaded_at_registered_U"]["wave_ratio"])
    floor, ceiling = CFG["field_speed_floor"], CFG["global_speed_ceiling"]
    assert photon > floor and ceiling == .96
    covers = [cover(n, d, ceiling) for n, d in CFG["mass_ratios"]]
    # Cross-check directions by an independent matrix eigenvalue and central differences.
    rng = np.random.default_rng(3508)
    for n, d in CFG["mass_ratios"]:
        for k in rng.uniform(-math.pi, math.pi, size=(40, 3)):
            step = 1e-5
            v = [(independent_band(k + step * e, n/d) - independent_band(k - step * e, n/d))
                 / (2 * step) for e in np.eye(3)]
            assert np.linalg.norm(v) < ceiling
    c_m_ns = CFG["speed_of_light_m_s"] * 1e-9
    length = CFG["distance_m"]
    max_beta = ceiling / floor
    minimum_time = length / (c_m_ns * max_beta)
    flights = []
    for row in CFG["constant_energy_drifts"]:
        latest = row["time_ns"] + CFG["absolute_timing_ns"]
        beta = length / (c_m_ns * latest)
        assert beta > max_beta
        flights.append({**row, "latest_time_ns": latest, "minimum_observed_beta": beta,
                        "time_margin_ns": minimum_time - latest,
                        "maximum_path_m_for_candidate_to_survive": max_beta * c_m_ns * latest,
                        "largest_compatible_native_photon_speed_at_ceiling": ceiling / beta})
    return {"global_transport_bounds": covers, "loaded_native_photon_speed": photon,
            "conservative_beta_upper": max_beta, "minimum_flight_ns": minimum_time,
            "drift_comparisons": flights}


def matches(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(matches(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(matches(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=2e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = run()
    dest = HERE / "independent_results.json"
    if check:
        assert matches(result, json.loads(dest.read_bytes()))
        print("3508: complete momentum enclosure and independent beam transit checks passed")
    else:
        dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
