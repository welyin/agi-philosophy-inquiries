"""Two incompatible reads of the actual ordered electric-flux pointers."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RECORDS = (3, 1, 0)


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-13)


def projector(vector):
    return np.outer(vector, vector.conj())


def edge_history(address, initial_work):
    low = [-1] * 3
    low[address] = 1
    high = [-1] * 3
    field, work = 0, initial_work
    initial_gauss = field - sum(high), -field - sum(low)
    initial_energy = work + field ** 2 / 4 + (3 + sum(high)) / 2
    flags = []
    for i in range(3):
        if low[i] != high[i] and work >= 2:
            work -= 2
            field += 2
            low[i], high[i] = high[i], low[i]
        assert (field - sum(high), -field - sum(low)) == initial_gauss
        assert work + field ** 2 / 4 + (3 + sum(high)) / 2 == initial_energy
        if i < 2:
            flags.append(int(field == 2))
    return high, flags[0] * 2 + flags[1], field, work


def two_reads():
    qutrit = np.eye(3)
    meter = np.eye(4)
    pair = np.column_stack([np.kron(v, v) for v in qutrit])
    paths = np.column_stack([np.kron(pair[:, i], meter[r]) for i, r in enumerate(RECORDS)])
    target = paths @ (np.ones(3) / np.sqrt(3))
    pure, replay = projector(target), paths @ paths.T / 3
    z_read = paths @ paths.T
    fourier = np.exp(2j * np.pi * np.outer(np.arange(3), np.arange(3))/3) / np.sqrt(3)
    fourier_pairs = np.kron(fourier, fourier.conj()) @ pair
    matched = fourier_pairs @ fourier_pairs.conj().T
    x_read = np.zeros((36, 36), dtype=complex)
    for y in range(4):
        signs = np.array([(-1) ** ((y & r).bit_count()) for r in range(4)])
        y_wave = signs / 2
        correction = np.diag(signs[list(RECORDS)])
        recovered_tagged = np.kron(np.eye(9), y_wave.reshape(1, 4)) @ paths
        local = np.kron(qutrit, correction)
        close(local @ recovered_tagged, pair / 2)
        effect = np.kron(local @ matched @ local, projector(y_wave))
        close(np.trace(effect @ pure), 1/4)
        close(np.trace(effect @ replay), 1/12)
        x_read += effect
    close(z_read @ x_read, pure)
    close(x_read @ z_read, pure)
    close(x_read @ x_read, x_read)
    difference = (pure - replay).reshape(3, 3, 4, 3, 3, 4)
    for part in range(3):
        close(np.trace(difference, axis1=part, axis2=part+3), 0)
        singleton = np.moveaxis(target.reshape(3,3,4), part, 0)
        weights = np.linalg.svd(singleton.reshape(singleton.shape[0], -1), compute_uv=False)**2
        close(max(weights), 1/3)
    white = np.eye(36)/36
    close(np.trace(z_read @ white), 1/12)
    close(np.trace(x_read @ white), 1/3)


def calculate():
    for address, record in enumerate(RECORDS):
        for work in range(5):
            at_target, pointer, field, remainder = edge_history(address, work)
            assert field == 2 * (work >= 2)
            assert remainder == work-field
            assert pointer == (record if work >= 2 else 0)
            assert at_target.count(1) == int(work >= 2)
    two_reads()
    r = Fraction(1, 3)
    ready = sum(r**j for j in (2,3,4))/sum(r**j for j in range(5))
    source = ready * Fraction(3, 8)
    assert ready == Fraction(13,121)
    return {
        "ordered_records_after_two_slots": ["11", "01", "00"],
        "genuine_basis_pass_rates_Z_X": ["1", "1"],
        "which_address_copy_basis_pass_rates_Z_X": ["1", "1/3"],
        "biseparable_sum_bound_attained": "4/3",
        "max_equal_probabilities_for_any_bipartition_Schmidt_squared": "1/3",
        "white_fraction_replaced_by_ideal_for_strict_witness_must_exceed": "11/19",
        "gibbs_ladder_ratio": str(r), "ready_given_pair": str(ready),
        "ready_given_root_and_physical_receiver": str(source),
        "full_root_probability_of_given_X_pointer_page_and_equal_complementary_addresses":
        {"genuine": str(source/4), "hidden_copy": str(source/12)},
        "unknown_input_probability_per_correctable_X_page_conditional_ready": "1/4"
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = json.dumps(calculate(), ensure_ascii=False, indent=2) + "\n"
    output = HERE / "independent_results.json"
    if args.check:
        assert payload == output.read_text(encoding="utf-8")
    else:
        output.write_bytes(payload.encode("utf-8"))
    print("2284 independent", sha256(payload.encode("utf-8")).hexdigest()[:12])

