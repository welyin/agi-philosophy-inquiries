"""Static phonon-assisted side trap on the physical ladder of round 2447."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def evolve(hopping, time, start):
    # Real adjacency and its graph support are retained at every Taylor order.
    # This avoids cancellation of far-end amplitudes below eigensolver accuracy.
    term = np.zeros(hopping.shape[0], dtype=complex)
    term[start] = 1
    state = term.copy()
    for order in range(1, 101):
        term = (-1j * time / order) * (hopping @ term)
        state += term
    eigenvalues, modes = np.linalg.eigh(hopping)
    spectral = modes @ (np.exp(-1j * time * eigenvalues) * modes[start])
    assert np.max(np.abs(state - spectral)) < 3e-14
    return state


def ladder_with_trap(size, step, target, coupling):
    matrix = np.zeros((size + 1, size + 1))
    for j in range(size):
        k = (j + step) % size
        matrix[j, k] = matrix[k, j] = 0.5
    matrix[size, target] = matrix[target, size] = coupling
    return matrix


def sig(value):
    return float(format(float(value), ".12g"))


def verify_phonon_subspace(gap, coupling):
    # Test the actual bare detuning and both directions of the phonon-assisted contact.
    ring_size = 7
    target = 1
    graph = ladder_with_trap(ring_size, 1, target, coupling)
    source_to_store = np.zeros_like(graph)
    source_to_store[-1, target] = 1
    bare = graph - coupling * (source_to_store + source_to_store.T)
    bare[-1, -1] -= gap
    number = np.diag([0., 1., 2.])
    create = np.diag(np.sqrt([1., 2.]), -1)
    contact = coupling * np.kron(source_to_store, create)
    full = np.kron(bare, np.eye(3)) + np.kron(np.eye(ring_size + 1), gap * number) + contact + contact.T
    original = [3 * j for j in range(ring_size)] + [3 * ring_size + 1]
    other = [j for j in range(len(full)) if j not in original]
    assert np.allclose(full[np.ix_(original, original)], graph)
    assert not np.any(full[np.ix_(other, original)])


def compute():
    specification = json.loads((HERE / "inputs.json").read_bytes())
    parent_path = HERE / specification["parent_inputs"]
    parent = json.loads(parent_path.read_bytes())
    material = json.loads((parent_path.parent / parent["static_parent"]).read_bytes())
    old = json.loads((HERE / specification["parent_results"]).read_bytes())
    size = parent["N"]
    coupling = specification["coupling_over_leg_exchange"]
    gap = specification["mechanical_gap_over_leg_exchange"]
    verify_phonon_subspace(gap, coupling)
    time = specification["tau"]
    uncertainty = specification["clock_uncertainty"]
    threshold = specification["threshold_over_zero_point_rms"]
    p_vacuum = math.erfc(threshold / math.sqrt(2))
    p_one = p_vacuum + math.sqrt(2 / math.pi) * threshold * math.exp(-threshold**2 / 2)
    jr_over_jl = material["rung_exchange_K"] / material["leg_exchange_K"]
    xop = np.array([[0., 1.], [1., 0.]])
    leg_u = np.cos(time * jr_over_jl / 2) * np.eye(2) - 1j * np.sin(time * jr_over_jl / 2) * xop
    original_pair = np.array([1., 0., 0., 1.]) / math.sqrt(2.)
    rows = []
    for step in parent["leg_steps"]:
        for target in [specification["fixed_address"], specification["control_address"]]:
            hopping = ladder_with_trap(size, step, target, coupling)
            if step == 3:
                permuted = [(target + 3 * (j - target)) % size for j in range(size)] + [size]
                assert len(set(permuted)) == size + 1 and permuted[0] != 0
                assert permuted[target] == target and permuted[size] == size
                assert np.array_equal(hopping[np.ix_(permuted, permuted)],
                                      ladder_with_trap(size, 1, target, coupling))
            state = evolve(hopping, time, 0)
            trap = state[-1]
            probability = abs(trap)**2
            no = state.copy()
            no[-1] = 0
            yes = state - no
            source_moment = np.linalg.norm(hopping[:, 0])**2
            after = np.linalg.norm(hopping @ no)**2 + np.linalg.norm(hopping @ yes)**2
            cross = -2 * np.vdot(yes, hopping @ (hopping @ no)).real
            assert abs(after - source_moment - cross) < 2e-14
            assert abs(np.vdot(no, hopping @ no)) < 2e-14
            assert abs(np.vdot(yes, hopping @ no).real) < 2e-14
            received = trap * np.kron(leg_u, np.eye(2)) @ original_pair
            restored = np.kron(leg_u.conj().T, np.eye(2)) @ received
            assert np.linalg.norm(restored / trap - original_pair) < 1.e-13
            old_row = next(x for x in old["fixed_address_routes"]
                           if x["detector_rung"] == target and x["leg_step"] == step)
            distance = old_row["minimum_hops"] + 1
            norm_bound = 1. + coupling
            s = norm_bound * (time + uncertainty)
            amplitude_upper = min(1., s**distance / math.factorial(distance)
                                  / (1 - s / (distance + 1))) if s < distance + 1 else 1.
            amplitude_lower = max(0., abs(trap) - coupling * uncertainty)
            for tcheck in (time - uncertainty, time + uncertainty):
                tested = abs(evolve(hopping, tcheck, 0)[-1])
                assert amplitude_lower - 1e-15 <= tested <= amplitude_upper + 1e-15
            rows.append({
                "leg_step": step, "address": target, "min_hops_to_store": distance,
                "unloaded_rung_occupancy": old_row["probability"],
                "stored_and_one_phonon": sig(probability),
                "mean_mechanical_gain_over_J_parallel": sig(gap * probability),
                "window_storage_probability_lower": sig(amplitude_lower**2),
                "window_storage_probability_upper": sig(amplitude_upper**2),
                "all_launches_stretch_tail": sig(p_vacuum + (p_one - p_vacuum) * probability),
                "joint_storage_and_stretch_tail": sig(p_one * probability),
                "inspection_delta_total_energy_variance_over_J_parallel_squared": sig(cross)
            })
    assert rows[0]["window_storage_probability_lower"] > .02
    assert rows[2]["window_storage_probability_upper"] < 1e-25
    assert abs(rows[0]["inspection_delta_total_energy_variance_over_J_parallel_squared"]) > .01
    return {
        "round": 2448, "single_flip_graph_dimension": size + 1,
        "ps_per_tau": old["finite_window_ps"],
        "mechanical_gap_over_kB_in_kelvin": sig(gap * material["leg_exchange_K"]),
        "stretch_tail_vacuum": sig(p_vacuum), "stretch_tail_one_phonon": sig(p_one),
        "blind_position_elicited_TV_between_number_states": sig(p_one - p_vacuum),
        "rows": rows
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(compute(), indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    result = HERE / "results.json"
    if args.check or result.exists():
        assert result.read_bytes() == data
    else:
        with result.open("xb") as stream:
            stream.write(data)
    print("2448 primary", hashlib.sha256(data).hexdigest()[:12])
