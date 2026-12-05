"""Check compression with complex channels and physical nearest-neighbor routes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def random_channel(input_size, output_size, environment, rng):
    shape = (environment * output_size, input_size)
    entries = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    isometry, _ = np.linalg.qr(entries, mode="reduced")
    operators = isometry.reshape(environment, output_size, input_size)
    assert np.allclose(sum(op.conj().T @ op for op in operators), np.eye(input_size))
    return operators


def bell_probability(encoder, decoder):
    size = encoder[0].shape[1]
    return sum(abs(np.trace(left @ right)) ** 2
               for left in encoder for right in decoder) / size ** 2


def test_compression(rng):
    rows = []
    for q in SPEC["qudit_dimensions"]:
        k, n = 2, 2 * q
        encoder = np.eye(n).reshape(q, k, n)
        decoder = [np.eye(n)[:, :k]]
        exact = bell_probability(encoder, decoder)
        assert np.isclose(exact, 1 / q ** 2)
        samples = [bell_probability(random_channel(n, k, q + 1, rng),
                                     random_channel(k, n, 2, rng)) for _ in range(24)]
        assert max(samples) < exact
        rows.append({"q": q, "window_bound_attained": round(exact, 10),
                     "largest_of_24_sampled_channels": round(float(max(samples)), 10)})
    return rows


def test_window_routes():
    rows = []
    for depth in SPEC["test_depths"]:
        sites = 3 * depth + 1
        labels = list(range(1, sites + 1))
        for left in range(2 * depth - 1, depth - 1, -1):
            labels[left - 1], labels[left] = labels[left], labels[left - 1]
        actual = labels[depth:2 * depth + 1]
        assert actual[:-1] == list(range(depth, 2 * depth))
        assert actual[-1] == 2 * depth + 1
        rows.append({"depth": depth, "ring_length": sites,
                     "expected_inputs": list(range(depth, 2 * depth + 1)),
                     "actual_at_frozen_receivers": actual})
    return rows


def two_rail_schedule(sites):
    layers = [[(i, sites + i) for i in range(sites)]]
    interior = sites if sites % 2 == 0 else sites - 1
    for parity in range(2):
        layers.append([(sites + i, (i + 1) % sites) for i in range(parity, interior, 2)])
    if sites % 2:
        layers.append([(2 * sites - 1, 0)])
    for layer in layers[1:]:
        occupied = [i % sites for pair in layer for i in pair]
        assert len(set(occupied)) == len(occupied)

    labels = list(range(2 * sites))
    def apply_order(order):
        for layer in order:
            for left, right in layer:
                labels[left], labels[right] = labels[right], labels[left]
    apply_order(layers)
    assert labels[:sites] == [(i - 1) % sites for i in range(sites)]
    assert labels[sites:] == [sites + (i + 1) % sites for i in range(sites)]
    apply_order(reversed(layers))
    assert labels == list(range(2 * sites))
    return {"sites": sites, "layers_each_way": len(layers)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(SPEC["random_seed"])
    result = {"round": 2731, "compression_tests": test_compression(rng),
              "sharp_window_routes": test_window_routes(),
              "two_rail_forward_and_reverse": [two_rail_schedule(n) for n in (5, 6, 11, 12)]}
    raw = (json.dumps(result, indent=2) + "\n").encode()
    dest = HERE / "results.json"
    if args.check:
        assert raw == dest.read_bytes()
    else:
        dest.write_bytes(raw)
    print("2731 verified", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
