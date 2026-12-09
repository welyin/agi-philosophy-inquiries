"""A first-quantized 3-electron calculation and the hard-core one-hole crossing."""
import argparse
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SITES = range(4)
PAIRS = list(itertools.combinations(SITES, 2))
ONE = np.eye(4)
WEDGE = np.stack([(np.kron(ONE[a], ONE[b]) - np.kron(ONE[b], ONE[a])) / np.sqrt(2)
                  for a, b in PAIRS], axis=1)
QUARTET = np.zeros((24, 4))
for column, (a, b, c) in enumerate(itertools.combinations(SITES, 3)):
    for pair, down, sign in [((a, b), c, 1), ((a, c), b, -1), ((b, c), a, 1)]:
        QUARTET[4 * PAIRS.index(pair) + down, column] = sign / np.sqrt(3)
COMPLEMENT = np.linalg.qr(QUARTET, mode="complete")[0][:, 4:]


def ring(edges, angle, onsite):
    h = np.diag(np.asarray(onsite, dtype=complex))
    for i, t in enumerate(edges):
        j = (i + 1) % 4
        h[i, j] = -t * (np.exp(1j * angle) if j == 0 else 1)
        h[j, i] = h[i, j].conjugate()
    return h


def finite_gap(edges, onsite_u, angle):
    h = ring(edges, angle, np.zeros(4))
    h_pair = WEDGE.T @ (np.kron(h, ONE) + np.kron(ONE, h)) @ WEDGE
    three = np.kron(h_pair, ONE) + np.kron(np.eye(6), h)
    three += np.diag([onsite_u[k] if k in pair else 0 for pair in PAIRS for k in SITES])
    assert np.linalg.norm(QUARTET.T @ three @ COMPLEMENT) < 1e-10
    high = np.sum(np.linalg.eigvalsh(h)[:3])
    assert abs(np.linalg.eigvalsh(QUARTET.T @ three @ QUARTET)[0] - high) < 1e-9
    low = np.linalg.eigvalsh(COMPLEMENT.T @ three @ COMPLEMENT)[0]
    return float(low - high)


def crossing(fn):
    lo, hi = 0, math.pi
    assert fn(lo) > 0 and fn(hi) < 0
    for _ in range(52):
        mid = (lo + hi) / 2
        if fn(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def solve():
    inputs = json.loads((HERE / "inputs.json").read_bytes())
    field_inputs = json.loads((HERE / "field_inputs.json").read_bytes())
    flux_quantum = field_inputs["h_J_s"] / field_inputs["e_C"]

    def field_mT(angle, side_nm):
        return 1e3 * flux_quantum * angle / (2 * math.pi * (side_nm * 1e-9)**2)

    hard = {}
    for name, (edges, levels) in {
            "uniform": ([16]*4, [0]*4),
            "asymmetric_with_disorder": ([19, 15, 17, 19], [4, -2, 1, 5]),
            "nearly_cut": ([9, .02, 11, 4], [4, 1, -7, 2])}.items():
        def hard_gap(angle):
            energy = lambda a: np.linalg.eigvalsh(ring(edges, a, levels))[0]
            low = min(energy(angle + shift) for shift in [-2*math.pi/3, 2*math.pi/3])
            return float(low - energy(angle))
        root = crossing(hard_gap)
        assert abs(root - math.pi/3) < 1e-9
        hard[name] = root
    menus = inputs["menus"]
    values = {}
    for name, edges in [("fig4_ring", menus["ring"]["t"]),
                        ("fig4_weakened", menus["weakened"]["t"]),
                        ("fig4_open", menus["open"]["t"]),
                        ("illustrative_uniform", [inputs["generic_detuning_scan"]["common_t"]]*4)]:
        gap = lambda angle: finite_gap(edges, inputs["onsite_U"], angle)
        values[name] = {"zero_gap_microeV": gap(0), "pi_gap_microeV": gap(math.pi)}
        if name == "fig4_open":
            assert abs(gap(0) - gap(1.7)) < 1e-10
        else:
            root = crossing(gap)
            values[name]["orbital_crossing_angle"] = root
            values[name]["orbital_mT_at_150_nm"] = field_mT(root, 150)
    return {"hard_core_angle": hard, "finite_U": values,
            "hard_core_mT_by_assumed_side_nm": {
                str(side): field_mT(math.pi/3, side) for side in field_inputs["model_sides_nm"]}}


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k, v in a.items():
            compare(v, b[k])
    else:
        np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-10)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--write", action="store_true")
    args = p.parse_args()
    out = solve()
    result = HERE / "independent_results.json"
    if args.write:
        with result.open("x", encoding="utf8") as target:
            target.write(json.dumps(out, indent=2) + "\n")
    else:
        compare(out, json.loads(result.read_bytes()))
        subprocess.run([sys.executable, "-B", str(HERE / "empirical_check.py"), "--check"], check=True)
        print("2985 first-quantized spin sectors and orbital crossing checked.")
