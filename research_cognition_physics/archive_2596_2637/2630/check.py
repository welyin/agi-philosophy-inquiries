"""Same two physical heat ports, conserved packets and two transverse pencils."""

import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np


def energy_instrument(receiver, source, rate, dims):
    """Two energy measurements around an energy conserving partial swap on 5 x 5."""
    low, high = dims
    count = low + high
    bits = np.array([0] * low + [1] * high)
    swap = np.eye(count**2).reshape(count, count, -1).transpose(1, 0, 2).reshape(count**2, -1)
    unitary = math.sqrt(1 - float(rate)) * np.eye(count**2) + 1j * math.sqrt(float(rate)) * swap
    assert np.allclose(unitary.T.conj() @ unitary, np.eye(count**2))
    total_energy = np.add.outer(bits, bits).ravel()
    assert np.allclose(total_energy[:, None] * unitary, unitary * total_energy)

    def spectrum(p):
        return np.array([(1 - float(p)) / low] * low + [float(p) / high] * high)

    initial = np.kron(spectrum(receiver), spectrum(source))
    transition = abs(unitary) ** 2 * initial[None, :]
    receiver_energies = np.repeat(bits, count)
    shifts = receiver_energies[:, None] - receiver_energies
    measured = [transition[shifts == x].sum() for x in (-1, 0, 1)]
    received_spectrum = transition.sum(axis=1).reshape(count, count).sum(axis=1)
    return measured, received_spectrum


def run(spec):
    receiver = F(spec["receiver_high"])
    dims = spec["block_dimensions"]
    drift = F(spec["affine_drift"])
    kicks = list(map(F, spec["single_packet_optical_impulse_eigenvalues"]))
    assert all(0 < 2 * drift * k < 1 for k in kicks)

    def jacobi_area(packets):
        return math.prod(1 - drift * packets * k for k in kicks)

    baseline = jacobi_area(1)
    normalized = [jacobi_area(n) / baseline for n in range(3)]
    b = [drift * k / (1 - drift * k) for k in kicks]
    trace, determinant = sum(b), math.prod(b)
    rows = {}
    for contact in spec["contacts"]:
        source, rate = F(contact["source_high"]), F(contact["exchange_probability"])
        plus = (1 - receiver) * source * rate
        minus = receiver * (1 - source) * rate
        event_probs = [minus, 1 - minus - plus, plus]
        measured, spectrum = energy_instrument(receiver, source, rate, dims)
        assert np.allclose(measured, [float(p) for p in event_probs])
        mean, traffic = plus - minus, plus + minus
        final = receiver + mean
        assert np.allclose(spectrum, [float(1 - final) / dims[0]] * dims[0]
                           + [float(final) / dims[1]] * dims[1])
        receiver_area = sum(p * a for p, a in zip(event_probs, normalized))
        source_area = sum(p * a for p, a in zip(event_probs, reversed(normalized)))
        assert (source_area - receiver_area) / 2 == trace * mean
        assert (receiver_area + source_area) / 2 - 1 == determinant * traffic
        mean_field_area = jacobi_area(1 + mean) / baseline
        assert receiver_area - mean_field_area == determinant * (traffic - mean**2)
        for r in (0, 1):
            for s in (0, 1):
                for rp, sp in ((r, s), (s, r)):
                    shift = rp - r
                    assert (rp + 1 - r, sp + 1 - s) == (1 + shift, 1 - shift)
        rows[contact["name"]] = {
            "probabilities_minus_zero_plus": list(map(str, event_probs)),
            "arrival_high": str(final), "mean_heat_in_gap_units": str(mean),
            "second_moment_in_gap_squared": str(traffic),
            "mean_relative_areas": [str(receiver_area), str(source_area)],
            "relative_area_if_only_mean_impulse_acts": str(mean_field_area),
            "sum_of_packets_each_shot": 2,
        }
    difference = F(rows["full"]["mean_relative_areas"][0]) - F(rows["half"]["mean_relative_areas"][0])
    assert rows["half"]["arrival_high"] == rows["full"]["arrival_high"] == "1/5"
    assert difference == F(6, 49) * determinant == F(3, 980)
    return {"single_packet_area": str(baseline), "impulse_relative_to_one_packet": list(map(str, b)),
            "normalized_areas_n0_n1_n2": list(map(str, normalized)),
            "rows": rows, "matched_receiver_area_difference": str(difference)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    root = Path(__file__).resolve().parent
    values = run(json.loads((root / "inputs.json").read_text(encoding="utf-8")))
    path = root / "results.json"
    if parser.parse_args().check:
        assert values == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("PASS", hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:12])
