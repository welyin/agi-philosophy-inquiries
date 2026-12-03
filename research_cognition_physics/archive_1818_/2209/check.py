"""Joint momentum and site readout for a two-mode matter probe on the frozen 2208 chain."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def previous_chain():
    spec = importlib.util.spec_from_file_location("chain_geometry_2208", HERE.parent / "2208" / "check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def norm2(v):
    return float(np.vdot(v, v).real)


def close(left, right):
    np.testing.assert_allclose(left, right, rtol=2e-11, atol=2e-12)


def calculate():
    data = json.loads((HERE / "inputs.json").read_bytes())
    old = previous_chain()
    length = old.CONFIG["prospective_open_sites"]
    pairs = old.STATES
    start = old.INDEX[tuple(old.CONFIG["initial_sites_zero_based"])]
    mate = [old.INDEX[(length-1-j, length-1-i)] for i, j in pairs]
    fixed = np.array(mate) == np.arange(len(pairs))
    rate = old.CONFIG["microscopic_exchange_per_hbar_per_second"]
    delta = old.CONFIG["microscopic_anisotropy"]
    hop = np.zeros((len(pairs), len(pairs)))
    for index, neighbors in enumerate(old.ADJ):
        hop[index, neighbors] = -0.5
    h = hop - np.diag(np.asarray(old.D2) * delta / 2)
    close(h[np.ix_(mate, mate)], h)
    energies, modes = np.linalg.eigh(h)

    def evolve(state, milliseconds):
        return modes @ (np.exp(-1j * energies * rate * milliseconds / 1000) * (modes.T @ state))

    state = np.eye(1, len(pairs), start).ravel()
    at_pulse = evolve(state, old.CONFIG["holdout_time_ms"])
    close(at_pulse, at_pulse[mate])
    weight = np.array([(-1)**i + (-1)**j for i, j in pairs])
    close(weight[mate], -weight)
    positive, negative = weight > 0, weight < 0
    even_probability = norm2(at_pulse[weight != 0])

    p_single = data["single_fixed_site_probe_flip_probability"]
    angle = math.asin(math.sqrt(p_single))
    transmit = np.cos(angle * weight)
    scatter = -1j * np.sin(angle * weight)
    # Explicit ordered composition of the two elementary site rotations.
    for k, (i, j) in enumerate(pairs):
        alpha, gamma = angle * (-1)**i, angle * (-1)**j
        close(transmit[k], math.cos(alpha) * math.cos(gamma) - math.sin(alpha) * math.sin(gamma))
        close(scatter[k], -1j * (math.sin(alpha) * math.cos(gamma) + math.cos(alpha) * math.sin(gamma)))
    no_recoil = transmit * at_pulse
    rebound = scatter * at_pulse
    p_flip = norm2(rebound)
    close(p_flip, 4 * p_single * (1 - p_single) * even_probability)
    close(norm2(no_recoil) + p_flip, 1)
    close(rebound[mate], -rebound)
    t2 = data["mirror_symmetric_second_free_leg_ms"]
    after0, after1 = evolve(no_recoil, t2), evolve(rebound, t2)
    even_path = evolve(rebound * positive, t2)
    odd_path = evolve(rebound * negative, t2)
    close(after1, even_path + odd_path)
    closed = norm2(after1[fixed])
    which_marked = norm2(even_path[fixed]) + norm2(odd_path[fixed])
    close(closed, 0)
    assert which_marked > 0.01
    # Real overlap eta of a possible sublattice log: the two fixed-pair path amplitudes are opposite.
    for overlap in (0, 0.25, 0.9, 1):
        direct = which_marked + 2 * overlap * np.vdot(even_path[fixed], odd_path[fixed]).real
        close(direct, (1 - overlap) * which_marked)
    before_hop = float(np.vdot(at_pulse, hop @ at_pulse).real)
    energy_change = float((np.vdot(no_recoil, h @ no_recoil) + np.vdot(rebound, h @ rebound)
                           - np.vdot(at_pulse, h @ at_pulse)).real)
    close(energy_change, (math.cos(2*angle) - 1) * before_hop)
    marked_energy = sum(np.vdot(v, h @ v).real for v in (no_recoil, rebound * positive, rebound * negative))
    close(marked_energy, np.vdot(at_pulse, h @ at_pulse).real + energy_change)
    max_clock_error = data["illustrative_energy_readout_max_abs_probability_error"]
    stat_budget = data["illustrative_joint_probability_systematic_error"]
    assert which_marked > 2 * stat_budget
    # A finite sine-weight energy rail: orthogonal controlled shifts need no
    # factor proportional to the Hilbert-space dimension in the norm bound.
    width = math.ceil(math.pi / (2 * math.asin(max_clock_error / 4)) - 1)
    levels = np.arange(1, width + 1)
    amplitudes = math.sqrt(2 / (width + 1)) * np.sin(math.pi * levels / (width + 1))
    close(norm2(amplitudes), 1)
    close(amplitudes[1:] @ amplitudes[:-1], math.cos(math.pi / (width + 1)))
    compilation_bound = 4 * math.sin(math.pi / (2 * (width + 1)))
    assert compilation_bound <= max_clock_error < 4 * math.sin(math.pi / (2 * width))
    orbit_lower = p_flip - 2*max_clock_error
    system_width = math.ceil(math.pi / math.asin(math.sqrt(max_clock_error)/2) - 1)
    delta_rail = math.sin(math.pi / (system_width + 1))**2
    assert 4 * delta_rail <= max_clock_error < 4 * math.sin(math.pi / system_width)**2

    # Project the spent rails onto their initial joint state on a separate set
    # of trials. Each input-output energy-label change then overlaps by c_L^2.
    # Resolve reflection parity before diagonalising to fix a symmetry-preserving
    # basis within any degeneracy. This applies even on a finite open chain.
    basis_columns = []
    identity = np.eye(len(pairs))
    for parity in (1, -1):
        columns = []
        for i, j in enumerate(mate):
            if i < j:
                columns.append((identity[:, i] + parity * identity[:, j])/math.sqrt(2))
            if i == j and parity == 1:
                columns.append(identity[:, i])
        block = np.column_stack(columns)
        _, vectors = np.linalg.eigh(block.T @ h @ block)
        basis_columns.append(block @ vectors)
    simultaneous = np.column_stack(basis_columns)
    close(simultaneous.T @ simultaneous, identity)
    returned = []
    for operation in (transmit, scatter):
        pinch = (simultaneous**2).T @ operation
        returned.append((1 - delta_rail) * operation * at_pulse
                        + delta_rail * (simultaneous @ (pinch * (simultaneous.T @ at_pulse))))
    return_probability = sum(norm2(v) for v in returned)
    flip_and_return = norm2(returned[1])
    close(norm2(evolve(returned[1], t2)[fixed]), 0)
    assert 0 < return_probability <= 1 and flip_and_return < p_flip < flip_and_return + 1-return_probability
    return {key: round(value, 10) for key, value in {
        "chain_even_separation_at_pulse": even_probability,
        "matter_probe_reversal_probability": p_flip,
        "mean_probe_momentum_change_in_half_reciprocal_units": -p_flip,
        "all_mirror_fixed_and_probe_reversed_joint": closed,
        "same_joint_with_sublattice_record": which_marked,
        "conditional_fixed_pair_with_sublattice_record_given_flip": which_marked / p_flip,
        "late_fixed_and_not_reversed_joint": norm2(after0[fixed]),
        "independent_product_of_coherent_marginals_for_dark_joint": p_flip * norm2(after0[fixed]),
        "chain_hopping_energy_before_in_Jex": before_hop,
        "chain_energy_increase_in_Jex": energy_change,
        "chain_energy_increase_divided_by_hbar_per_second": energy_change * rate,
        "stationary_source_uniform_effect_error_floor": p_flip / 2,
        "source_time_orbit_trace_distance_min_at_stated_error": orbit_lower,
        "required_source_energy_sd_over_hbar_per_second": math.asin(orbit_lower) / (old.CONFIG["holdout_time_ms"]/1000),
        "sufficient_occupied_levels_per_energy_rail": width,
        "sufficient_single_use_uniform_probability_error": compilation_bound,
        "maximum_energy_rails_in_witness": len(energies),
        "system_readouts_only_sufficient_occupied_levels_per_rail": system_width,
        "system_readouts_only_uniform_error_bound": 4 * delta_rail,
        "spent_battery_return_overlap_probability_smaller_rails": return_probability,
        "source_flip_unconditioned_lower_bound_smaller_rails": flip_and_return,
        "source_flip_unconditioned_upper_bound_smaller_rails": flip_and_return + 1 - return_probability,
        "max_hidden_record_overlap_defect_if_joint_probability_at_most_stated_systematic": stat_budget / which_marked
    }.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    target = HERE / "results.json"
    if args.check:
        assert result == json.loads(target.read_bytes())
        print("2209 verified two-site matter recoil, mirror joint readout, energetic and clock costs")
    else:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
