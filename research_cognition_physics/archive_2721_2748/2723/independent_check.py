"""Length of recorded paths and a sampling lower bound for adaptive one-pass receipts."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def adaptive_leaves(parameter, depth):
    branches = [1.0]
    for level in range(depth):
        new = []
        for label, weight in enumerate(branches):
            # Common feedback law; both phase and axis depend on the earlier record.
            axis = math.cos((label + 2) * 0.71 + level)
            offset = (label * 1.32 - level * 0.49)
            phase = parameter * axis + offset / 2
            new.extend([weight * math.cos(phase)**2, weight * math.sin(phase)**2])
        branches = new
    return np.array(branches)


def shot_bounds():
    records = []
    for delta in (0.04, 0.1, 0.24):
        for n in (3, 6, 10):
            p = adaptive_leaves(0.72, n)
            q = adaptive_leaves(0.72 + delta, n)
            assert np.isclose(p.sum(), 1) and np.isclose(q.sum(), 1)
            bc = float(np.sqrt(p * q).sum())
            tv = float(np.abs(p - q).sum() / 2)
            floor = math.cos(delta)**n
            assert bc >= floor - 1e-12
            assert tv <= math.sqrt(1 - floor**2) + 1e-12
            records.append([delta, n, round(bc, 10), round(tv, 10)])
    return records


def length_checks():
    # Non-straight path with each coarse leg already saturated; refine every leg.
    vertices = np.array([[0, 0, 0], [3, 4, 0], [3, 4, 12], [0, 8, 12]], dtype=float)
    legs = np.linalg.norm(np.diff(vertices, axis=0), axis=1)
    estimates = []
    for subdivisions in (1, 2, 4, 8, 16, 64, 256, 1024):
        observed = subdivisions * np.sin(np.minimum(legs / subdivisions, math.pi/2)).sum()
        estimates.append(round(float(observed), 10))
    expected = 22
    assert min(np.diff(estimates)) > 0
    assert expected - estimates[-1] < 0.001
    # Two paths with the identical discrete endpoints and very different lengths.
    assert float(np.linalg.norm(vertices[-1] - vertices[0])) < expected
    return estimates


def run():
    samples = shot_bounds()
    n_floor = {}
    for delta in (0.1, 0.05, 0.025):
        eta = 0.05
        count = math.ceil(math.log(4*eta*(1-eta)) / (2 * math.log(math.cos(delta))))
        n_floor[str(delta)] = count
    return {"round": 2723, "dyadic_polygon_length_measurements": length_checks(),
            "polygon_true_length": 22, "feedback_receipt_tests_delta_depth_overlap_tv": samples,
            "necessary_passes_at_95pct_success_for_each_candidate": n_floor}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    dest = HERE / "independent_results.json"
    actual = run()
    if cli.parse_args().check:
        assert json.loads(dest.read_text(encoding="utf8")) == actual
    else:
        dest.write_text(json.dumps(actual, indent=2) + "\n", encoding="utf8")
    print("2723 independent verified", hashlib.sha256(dest.read_bytes()).hexdigest()[:12])
