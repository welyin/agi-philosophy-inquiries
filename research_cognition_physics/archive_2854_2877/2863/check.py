"""Cross-check the five-slot colour receiver, a number-conserving decoder and a causal gate."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8-sig"))


def trace_distance(left, right):
    return float(np.abs(np.linalg.eigvalsh(left - right)).sum() / 2)


def local_exchange():
    # Extend swap(N, one-excitation rail address) by identity off the one-particle sector.
    swap = np.eye(24)
    for i, j in itertools.product(range(3), repeat=2):
        source = i * 8 + (1 << j)
        dest = j * 8 + (1 << i)
        swap[source, source] = 0
        swap[dest, source] = 1
    assert np.array_equal(swap @ swap, np.eye(24))
    number = np.diag([x.bit_count() for _ in range(3) for x in range(8)])
    assert np.array_equal(number @ swap, swap @ number)
    code = np.eye(24)[:, [j * 8 + 1 for j in range(3)]]
    encoded = swap @ code
    assert np.array_equal(encoded, np.eye(24)[:, [1, 2, 4]])
    return code, encoded, swap


def complete_instruments():
    code, enc, swap = local_exchange()
    # B uses one excitation in two rails. Its active-rail occupation indexes its code.
    ideal = np.diag([(-1)**((j == 1) * b) for j in range(3) for b in range(2)])
    early, late = [], []
    for r, s in itertools.product(range(2), repeat=2):
        columns = []
        corrected = []
        for j, b in itertools.product(range(3), range(2)):
            vector = enc[:, j]
            out = np.zeros_like(vector)
            out_corrected = np.zeros_like(vector)
            for x in np.flatnonzero(vector):
                active = int(bool((x % 8) & 2))
                for bell_label in range(2):
                    if (bell_label ^ active) != r:
                        continue
                    remote = bell_label ^ r
                    amp = 0.5 * (-1)**(remote * b + s * remote)
                    out[x] += amp * vector[x]
                    out_corrected[x] += (-1)**(s * active) * amp * vector[x]
            columns.append(np.kron(code.T @ swap @ out, np.eye(2)[:, b]))
            corrected.append(np.kron(code.T @ swap @ out_corrected, np.eye(2)[:, b]))
        early.append(np.column_stack(columns))
        late.append(np.column_stack(corrected))
    assert all(np.allclose(branch, ideal / 2) for branch in late)
    for ks in [early, late]:
        assert np.allclose(sum(k.T @ k for k in ks), np.eye(6))
    plus = np.array([1, 1, 0]) / math.sqrt(2)
    test = np.kron(plus, np.array([1, 1]) / math.sqrt(2))
    def state_after(ks):
        return sum(np.outer(k @ test, k @ test) for k in ks)
    distance = trace_distance(state_after(early), state_after(late))
    assert abs(distance - 0.5) < 1e-14
    return distance


def calculate():
    c = read("inputs.json")
    ports, clocks = read(c["ports"]), read(c["clocks"])
    relay_spec, relay = read(c["relay_spec"]), read(c["relay"])
    colour, cal = read(c["colour"]), read(c["calibration"])
    hbar = c["hbar_GeV_s"]
    field_unit = cal["old_energy_unit_GeV"]
    time_unit = 4 * hbar / field_unit
    gap = clocks["gap"] * field_unit / 4
    assert abs(gap / cal["old_receiver_gap_GeV"] - 0.625) < 1e-12
    chart = time_unit * c["rail_time_scale_factor"]
    length = chart * c["physical_light_speed_m_s"] / clocks["c"]
    contact = c["local_exchange_duration_s"]
    full = relay["full_gate_at"] * chart + 2 * contact
    early_sample = relay_spec["early_deadline"] * chart
    late_sample = relay_spec["late_deadline"] * chart
    # First time allowance for decode applies in each alternative release experiment.
    assert relay["receiver_fired_at"] * chart + 2 * contact < early_sample
    assert early_sample < relay["return_arrives_at"] * chart + contact
    assert full < late_sample
    low, high = colour["one_way_all_trials_probability_interval"]
    pre = c["preparation_instrument_half_diamond_error"]
    post = (math.pi * c["fractional_contact_area_error"]
            + late_sample * c["total_residual_halfwidth_GeV"] / hbar
            + c["conditional_gate_and_transport_half_diamond_error"])
    conditional = pre / (low - pre) + post
    adapt = pre + high * post
    assert conditional < 0.01 and 0.5 * low - 2 * adapt > 0
    inactive_erased_fidelity = (2**2 + 1) / 9
    distance = complete_instruments()
    src = colour["physical_lower_time_s_excluding_readout_and_pumps"]
    return {
        "gap_GeV": gap, "two_initial_excitations_GeV": 2 * gap,
        "minimum_cells_per_rail_at_registered_cap": math.ceil(gap / c["single_cell_gap_cap_GeV"]),
        "old_time_unit_s": time_unit, "old_late_deadline_s": time_unit * relay_spec["late_deadline"],
        "colour_lower_time_s": src, "old_deadline_overrun_factor": src / (time_unit * relay_spec["late_deadline"]),
        "new_length_unit_m": length, "new_time_unit_s": chart,
        "coordinates_m": (np.array(ports["relation_docks"]) * length).tolist(),
        "slot_duration_s": chart * ports["clock_slot"], "local_contact_norm_GeV": math.pi * hbar / contact,
        "ready_to_late_decode_s": full, "late_deadline_slack_s": late_sample - full,
        "early_sample_s": early_sample, "return_arrival_after_encode_s": relay["return_arrives_at"] * chart + contact,
        "success_floor_after_initial_errors": low - pre, "post_error": post,
        "conditional_half_distance_error_bound": conditional,
        "all_trials_half_distance_error_per_timing_menu": adapt,
        "ideal_normalized_gate_distance": distance,
        "ideal_flagged_gate_distance_interval": [distance * low, distance * high],
        "robust_full_denominator_separation_lower": distance * low - 2 * adapt,
        "single_lost_rail_qutrit_entanglement_fidelity_after_flagged_recovery": inactive_erased_fidelity
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = calculate()
    if parser.parse_args().check:
        old = read("results.json")
        assert result.keys() == old.keys()
        for key in result:
            assert np.allclose(result[key], old[key], rtol=1e-12, atol=1e-55), key
    else:
        (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("2863 bridge, early release and flagged probabilities checked")
