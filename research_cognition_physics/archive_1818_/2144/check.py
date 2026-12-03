"""Finite-ring endpoint spectrum and a bounded local clock interference test."""
import argparse
import hashlib
import json
from math import cos, log, pi, sin, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def clean(value):
    return round(float(value), 10) or 0.0


def arc(x, r, sites):
    return np.array([int((i - x) % sites < r) for i in range(sites)])


def physical_matrix(sites, force, plus, minus, phase):
    width = sites - 1
    matrix = np.zeros((sites * width,) * 2, dtype=complex)
    for x in range(sites):
        for r in range(1, sites):
            a = x * width + r - 1
            n = arc(x, r, sites)
            charge = np.roll(n, 1) - n
            assert charge[x] == -1 and charge[(x + r) % sites] == 1
            assert np.sum(abs(charge)) == 2
            matrix[a, a] = force * (n @ n)
            if r + 1 == sites:
                continue
            for left, hop in ((x, plus), ((x - 1) % sites, minus * np.exp(1j * phase))):
                b = left * width + r
                assert np.sum(abs(n - arc(left, r + 1, sites))) == 1
                matrix[b, a] = -hop
                matrix[a, b] = -np.conjugate(hop)
    return matrix


def block_data(sites, force, plus, minus, phase):
    levels, weights, hopping = [], [], []
    edges = np.diag(np.ones(sites - 2), 1)
    for m in range(sites):
        hop = abs(plus + minus * np.exp(1j * (phase + 2 * pi * m / sites)))
        if hop < 1e-14:
            hop = 0.0
        hopping.append(hop)
        matrix = np.diag(force * np.arange(1, sites)) - hop * (edges + edges.T)
        values, vectors = np.linalg.eigh(matrix)
        levels.extend(values)
        weights.extend(vectors[0, :] ** 2 / sites)
    return np.array(levels), np.array(weights), np.array(hopping)


def response(levels, weights, force, tick, count):
    phase = (levels - force) * tick / 2
    filt = (np.sinc(count * phase / pi) / np.sinc(phase / pi)) ** 2
    assert np.all((filt >= 0) & (filt <= 1 + 1e-12))
    return float(weights @ filt)


def one_case(sites, force, plus, minus, phase):
    levels, weights, hopping = block_data(sites, force, plus, minus, phase)
    real_space = physical_matrix(sites, force, plus, minus, phase)
    physical_levels, physical_vectors = np.linalg.eigh(real_space)
    real_space_weights = abs(physical_vectors[0]) ** 2
    assert np.allclose(np.sort(levels), physical_levels, atol=1e-12, rtol=0)
    clock = CFG["clock_tick_in_hbar_over_J0"]
    count = CFG["number_of_time_addresses"]
    analytic_center = int(np.sum(hopping == 0)) / sites
    center_projector = np.abs(physical_levels - force) < 1e-11
    assert abs(sum(real_space_weights[center_projector]) - analytic_center) < 1e-12
    assert abs(sum(weights) - 1) < 1e-12
    maximum = plus + minus
    positive_min = min(hopping[hopping > 0])
    gap = min(force - 2 * maximum,
              2 * positive_min**2 / (sqrt(force**2 + 4 * positive_min**2) + force))
    actual_gap = min(np.abs(physical_levels[~center_projector] - force))
    assert 0 < gap <= actual_gap + 1e-12
    assert clock * ((sites - 2) * force + 2 * maximum) < pi
    residual = 1 / (count * sin(clock * gap / 2)) ** 2
    estimate = response(levels, weights, force, clock, count)
    assert abs(estimate - response(physical_levels, real_space_weights, force, clock, count)) < 1e-11
    assert analytic_center - 1e-12 <= estimate <= analytic_center + (1-analytic_center)*residual
    duration = CFG["time_for_return_example_in_hbar_over_J0"]
    packet = physical_vectors @ (np.exp(-1j * duration * physical_levels) * physical_vectors[0].conj())
    fixed = abs(packet[0])**2
    adjacent = sum(abs(packet[::sites-1])**2)
    assert 0 <= fixed <= adjacent <= 1 + 1e-12
    return {
        "physical_configurations": len(levels),
        "local_spectral_weight_at_f": clean(analytic_center),
        "min_nonzero_detuning_bound_over_J0": clean(gap),
        "min_nonzero_detuning_exact_over_J0": clean(actual_gap),
        "finite_clock_contrast_bounds": [clean(analytic_center), clean(analytic_center + (1-analytic_center)*residual)],
        "finite_clock_contrast": clean(estimate),
        "probability_positive_clock_output": clean((1 + estimate) / 2),
        "same_original_pair_return_at_example_time": clean(fixed),
        "anywhere_adjacent_at_example_time": clean(adjacent),
    }


def first_winding_moment(sites, force):
    # Gauge the whole extra phase onto the negative child's single seam. Integer
    # arithmetic keeps a small difference inside a large even moment exact.
    width = sites - 1
    count = sites * width
    moments = []
    for seam in (1, -1):
        edges = [[] for _ in range(count)]
        for x in range(sites):
            for r in range(1, sites):
                a = x * width + r - 1
                edges[a].append((a, force * r))
                if r < width:
                    for b, weight in ((a + 1, -1),
                                      (((x - 1) % sites) * width + r, -(seam if x == 0 else 1))):
                        edges[a].append((b, weight))
                        edges[b].append((a, weight))
        packet = [1] + [0] * (count - 1)
        moments.append([1])
        for _ in range(2 * sites):
            packet = [sum(weight * packet[b] for b, weight in row) for row in edges]
            moments[-1].append(packet[0])
    diff = [v-w for v, w in zip(*moments)]
    # A minimal winding uses M moves of each child, all in the same direction.
    ways = [1] + [0] * (width - 1)
    for _ in range(2 * sites):
        ways = [(ways[r-1] if r else 0) + (ways[r+1] if r+1 < width else 0) for r in range(width)]
    assert diff[:-1] == [0] * (2 * sites) and diff[-1] == 4 * ways[0]
    return {"equal_moments_through": 2*sites-1, "first_order": 2*sites,
            "shortest_paths_per_winding_direction": ways[0], "first_difference_in_J0_power_units": diff[-1]}


def evaluate():
    force = CFG["field_cost_per_occupied_bond_over_J0"]
    even = CFG["equal_even_sites"]
    odd = CFG["equal_odd_sites"]
    plus = CFG["positive_forward_hop_over_J0"]
    minus = CFG["negative_backward_hop_over_J0"]
    twist = pi * CFG["optional_material_twist_total_rad_in_pi"] / even
    cases = {
        "equal_even": one_case(even, force, plus, minus, 0),
        "equal_odd": one_case(odd, force, plus, minus, 0),
        "imbalance_even": one_case(even, force, *CFG["imbalanced_hops_over_J0"], 0),
        "even_with_independent_neutral_transport_twist": one_case(even, force, plus, minus, twist),
    }
    separation = cases["equal_even"]["finite_clock_contrast_bounds"][0] - max(
        item["finite_clock_contrast_bounds"][1] for name, item in cases.items() if name != "equal_even")
    shots = CFG["independent_accepted_trials_per_preparation"]
    alpha = CFG["joint_tail_probability_for_two_preparations"]
    statistical = sqrt(2 * log(4 / alpha) / shots)
    bias = CFG["allowed_control_and_readout_bias_in_contrast"]
    assert separation > 2 * (bias + statistical)
    count = CFG["number_of_time_addresses"]
    assert count == 2**(count.bit_length() - 1)
    tmax = (count - 1) * CFG["clock_tick_in_hbar_over_J0"]
    return {
        "cases": cases, "local_moment_twist_test_for_equal_unit_hops": first_winding_moment(even, int(force)),
        "fair_bits_per_time_choice": 2 * (count.bit_length() - 1),
        "maximum_wait_in_hbar_over_J0": clean(tmax),
        "illustrative_maximum_wait_seconds": clean(tmax / (2*pi*CFG["illustrative_J0_over_h_Hz"])),
        "pairwise_worst_contrast_gap_before_errors": clean(separation),
        "per_contrast_sampling_halfwidth_joint_two_runs": clean(statistical),
        "residual_pairwise_gap_with_statistical_and_control_budgets": clean(separation - 2*(statistical + bias)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    raw = (json.dumps(evaluate(), indent=2) + "\n").encode()
    dest = HERE / "results.json"
    if checking:
        if dest.read_bytes() != raw:
            raise ValueError("Finite clock or material spectrum differs from the registered output")
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
