"""Charged matter route echo with a finite, dynamical electric field."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def route(charge, levels, reserve):
    """Keep three edge batteries explicit, in an orientation fixed at site zero."""
    ports = []
    for n in levels:
        flux = [n] * 3
        battery = [reserve - n**2] * 3
        for edge in range(3):
            before = flux[edge]
            flux[edge] += charge
            battery[edge] -= flux[edge]**2 - before**2
            assert all(0 <= b <= reserve for b in battery)
            assert all(b + f**2 == reserve for b, f in zip(battery, flux))
            site = (edge + 1) % 3
            for j in range(3):
                assert flux[j - 1] - flux[j] == charge * (int(j == site) - int(j == 0))
        ports.append(tuple(flux + battery))
    return ports


def overlap(left, right):
    return np.array([[float(l == r) for r in right] for l in left])


def run():
    rng = np.random.default_rng(1925)
    u, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    u /= np.linalg.det(u) ** (1/3)
    clock = np.diag(np.exp(2j * math.pi * np.arange(3) / 3))
    swap = np.eye(9).reshape(3, 3, 3, 3).transpose(1, 0, 2, 3).reshape(9, 9)
    a = np.kron(u, np.eye(3))
    b = swap @ np.kron(np.eye(3), u) @ swap
    assert np.allclose(b.conj().T @ a, np.eye(9))
    bad = swap @ np.kron(np.eye(3), u @ clock) @ swap
    assert abs(np.trace(bad.conj().T @ a)) < 1e-13
    for d in range(1, 15):
        levels = range(d)
        ma = route(2, levels, (d + 1)**2)
        mb = route(-1, levels, (d + 1)**2)
        third = overlap(mb, ma)
        assert np.array_equal(third, np.diag(np.ones(d - 3), -3) if d > 3 else np.zeros((d, d)))
        upper = np.linalg.eigvalsh((third + third.T)/2)[-1]
        assert abs(upper - math.cos(math.pi / (math.ceil(d/3) + 1))) < 1e-13
    levels = range(6)
    three = overlap(route(-1, levels, 49), route(2, levels, 49))
    one = overlap(route(0, levels, 49), route(1, levels, 49))
    same = np.array([1, 0, 0, 1, 0, 0])/math.sqrt(2)
    across = np.ones(6)/math.sqrt(6)
    assert np.isclose(same @ three @ same, .5) and np.isclose(across @ three @ across, .5)
    assert np.isclose(same @ one @ same, 0) and np.isclose(across @ one @ across, 5/6)
    # A phase twist preserves all populations and every third winding.
    twisted = across * np.exp(2j * math.pi * np.arange(6)/3)
    assert np.isclose(np.vdot(twisted, three @ twisted), .5)
    assert np.isclose(np.vdot(twisted, one @ twisted).real, -5/12)
    return {"range_of_input_bin_counts": [1, 14], "reserve_per_edge_at_d6": 49,
            "max_cross_species_visibility_d6": .5,
            "bright_probability_matched_and_traceless_colour": [.75, .5],
            "same_bin_populations_and_max_cross_species_bright": [.75, .75],
            "unit_winding_bright_original_and_twisted": [round(11/12, 10), round(7/24, 10)],
            "third_visibility_saturated_with_zero_unit_visibility": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    output = json.dumps(result, indent=2) + "\n"
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert json.loads(target.read_text(encoding="utf8")) == result
    else:
        target.write_text(output, encoding="utf8")
    print("1925 independent", hashlib.sha256(output.encode()).hexdigest()[:12])
