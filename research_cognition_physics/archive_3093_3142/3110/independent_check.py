"""Retained and unconditional channels of a finite coherent Clifford controller."""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


OUT = Path(__file__).with_name("independent_results.json")


def symplectic(a, b):
    return (((a & 3) & (b >> 2)).bit_count() + ((a >> 2) & (b & 3)).bit_count()) % 2


def trios_and_exchange():
    trios = sorted({tuple(sorted((a, b, a ^ b)))
                    for a, b in itertools.combinations(range(1, 16), 2)
                    if not symplectic(a, b)})
    table = {line: i for i, line in enumerate(trios)}
    movement = np.zeros((len(trios), len(trios)))
    for line in trios:
        for v in range(1, 16):
            moved = tuple(sorted(a ^ (v if symplectic(a, v) else 0) for a in line))
            movement[table[moved], table[line]] += 1/15
    assert len(trios) == 15 and np.allclose(movement, movement.T)
    laplace = np.eye(len(trios)) - movement
    assert np.linalg.eigvalsh(laplace)[1] > 0
    return trios, laplace


def run():
    trios, laplace = trios_and_exchange()
    uniform = np.ones(15)/math.sqrt(15)
    marks = np.array([[a in line for line in trios] for a in range(1, 16)])
    assert np.allclose(marks.sum(axis=1), 3)
    potential = -10/9
    table = {}
    for theta in (math.pi/8, math.pi/4, math.pi/3):
        time = theta/(4/9)
        waves = []
        for mark in marks:
            h = laplace + potential*np.diag(mark.astype(float)) - potential*np.eye(15)
            energy, basis = np.linalg.eigh(h)
            waves.append(basis @ (np.exp(-1j*energy*time) * (basis.T @ uniform)))
        waves = np.array(waves)
        returns = waves @ uniform
        assert np.allclose(returns, returns[0])
        prob = float(abs(returns[0])**2)
        assert abs(prob - math.cos(theta)**2) < 1e-12
        pairs = waves @ waves.conj().T
        for a, b in itertools.combinations(range(1, 16), 2):
            pred = (5*prob-1)/4 if symplectic(a, b) else (1+5*prob)/6
            assert abs(pairs[a-1, b-1]-pred) < 1e-12
        table[str(round(time, 8))] = {
            "uniform_return_probability": round(prob, 10),
            "commuting_and_anticommuting_coherence":
                [round((1+5*prob)/6, 10), round((5*prob-1)/4, 10)],
            "unconditional_two_label_partner_fidelity":
                [round((7+5*prob)/12, 10), round((3+5*prob)/8, 10)]}
    return {"controller_trios": 15, "pairs_checked_at_each_time": 105,
            "comparison_L_over_15_transvections_gap_on_indicator": 2/3,
            "time_in_hbar_per_hop_scale": table}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.check:
        if result != json.loads(OUT.read_text(encoding="utf-8")):
            raise SystemExit("3110 independent output mismatch")
        print("3110 independent checks passed")
    else:
        OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
