"""Round 2722: geometry-free layout bound, verified on finite addresses and physical rails."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def unit_edges(size):
    for point in itertools.product(range(size), repeat=3):
        source = point[0] + size * point[1] + size**2 * point[2]
        for axis, step in enumerate((1, size, size**2)):
            if point[axis] < size - 1:
                yield source, source + step


def exchange(state, left, right):
    left_state = state[left].copy()
    state[left] = -1j * state[right]
    state[right] = -1j * left_state


def transport(stations, source, target):
    # Two columns of the state are an isometry basis. Acting correctly on both
    # columns with one common phase establishes the channel with any spectator.
    state = np.zeros((2 * stations, 2), dtype=complex)
    state[2*source:2*source+2] = np.eye(2)
    sign = 1 if target > source else -1
    pulses = 0
    for here in range(source, target, sign):
        there = here + sign
        exchange(state, 2*here, 2*there+1)
        exchange(state, 2*here+1, 2*there)
        pulses += 2
    distance = abs(target-source)
    if distance % 2:
        exchange(state, 2*target, 2*target+1)
        pulses += 1
    expected = np.zeros_like(state)
    expected[2*target:2*target+2] = (-1j)**(distance + distance % 2) * np.eye(2)
    assert np.array_equal(state, expected)
    return pulses


def evaluate():
    layout_results = []
    transportation = []
    for n in SPEC["side_lengths"]:
        edges = list(unit_edges(n))
        assert len(edges) == 3 * (n - 1) * n**2
        span = max(right-left for left, right in edges)
        bound = (n**2 + n + 3) // 3
        assert bound == -(-(n**3 - 1) // (3*(n-1))) and bound <= span == n**2
        layout_results.append({"n": n, "stations": n**3, "undirected_moves": len(edges),
                               "universal_minimum_layers_lower_bound": bound,
                               "lexicographic_maximum_cells_crossed": span})
        if n in SPEC["wire_test_side_lengths"]:
            counts = [transport(n**3, start, end) for edge in edges for start,end in (edge, edge[::-1])]
            assert max(counts) <= 2*n**2+1
            transportation.append({"n": n, "directed_moves": len(counts),
                                   "maximum_serial_cargo_pulses": max(counts)})
    return {"round": 2722, "layout": layout_results, "single_excitation_dispatch": transportation}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    raw = (json.dumps(evaluate(), ensure_ascii=False, indent=2) + "\n").encode()
    path = HERE / "results.json"
    if options.check:
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
    print("2722 verified", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
