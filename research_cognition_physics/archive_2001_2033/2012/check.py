"""Transcode the actual four-site code and replay its three physical edge slots."""
import argparse
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_bytes())


def close(left, right):
    np.testing.assert_allclose(left, right, rtol=0, atol=2e-12)


def turn(involution, angle):
    return np.cos(angle) * np.eye(len(involution)) - 1j * np.sin(angle) * involution


def path_rotation(permutation, angle):
    """Return the full two-path device, including the unmeasured output path."""
    ident = np.eye(len(permutation))
    split = np.kron(np.array([[1, 1], [1, -1]]) / np.sqrt(2), ident)
    controlled = np.block([[ident, 0*ident], [0*ident, permutation]])
    tag = split @ controlled @ split
    delay = np.kron(np.diag(np.exp(-1j * angle * np.array([1, -1]))), ident)
    return tag.conj().T @ delay @ tag


def calculate(cfg):
    birth = read(cfg["born"])
    swap_matrix = runpy.run_path(str(HERE / cfg["encoded_swaps"]))["permute_compact"]
    raw_rate = birth["success_probability_per_accepted_root"]
    assert raw_rate == .5 and birth["actual_C_ports"] == ["LLL", "RRL", "LRL", "RLL"]
    assert birth["original_C_patterns_root_plus_minus"] == [[0,0,1,1], [1,1,0,0]]
    assert cfg["flag_site"] == 1
    # Match the source convention: bit 0 is the + charge line.
    words = [list(w) for w in product((0, 1), repeat=4) if sum(w) == 2]
    ident = np.eye(len(words))
    pairs = list(combinations(range(4), 2))
    swaps = {p: swap_matrix(words, *p) for p in pairs}
    plus_words = [[0] + [int(j != k) for j in range(3)] for k in range(3)]
    plus = ident[:, [words.index(w) for w in plus_words]]
    minus = ident[:, [words.index([1-i for i in w]) for w in plus_words]]
    code = (plus - minus) / np.sqrt(2)
    j_all = plus @ minus.T + minus @ plus.T
    y_flag = plus @ plus.T - minus @ minus.T
    close(code.conj().T @ code, np.eye(3))
    close(y_flag @ j_all, -j_all @ y_flag)
    uniform = np.ones((6, 6)) / 6
    odd = code @ code.T
    even_two = ident - uniform - odd
    traces = []
    for swap in swaps.values():
        close(swap @ j_all, j_all @ swap)
        values = [np.trace(p @ swap) for p in (uniform, even_two, odd)]
        close(values, [1, 0, 1])
        traces.append([round(x) for x in values])
    doubles = []
    for sets in cfg["double_swaps"]:
        p, q = [tuple(k-1 for k in sites) for sites in sets]
        doubles.append(swaps[p] @ swaps[q])
    close(sum(doubles), ident + 2*j_all)
    for a, b in combinations(doubles, 2):
        close(a @ b, b @ a)

    alpha = np.pi * cfg["local_signed_angle_pi"]
    t = np.pi * cfg["partial_neutral_angle_pi"]
    anc0 = np.vstack((ident, 0*ident))
    device = np.kron(np.eye(2), turn(y_flag, -alpha))
    correct_minus = np.eye(12, dtype=complex)
    for double in doubles:
        unitary = path_rotation(double, t)
        close(unitary @ anc0, anc0 @ turn(double, t))
        device = unitary @ device
        correct_minus = path_rotation(double, 2*t) @ correct_minus
    phase = np.exp(1j * (alpha - t))
    close(device @ anc0 @ code, phase * anc0 @ plus)
    close(device.conj().T @ anc0 @ plus, phase.conjugate() * anc0 @ code)
    close(correct_minus @ anc0 @ minus, -1j * np.exp(-2j*t) * anc0 @ plus)
    for q in (plus, minus):
        k = q.T @ code
        close(k.T @ k, np.eye(3)/2)

    route = read(cfg["route_inputs"])
    relay = runpy.run_path(str(HERE / cfg["route_model"]))["move"]
    contact = runpy.run_path(str(HERE / cfg["charged_gate"]))["next_state"]
    dst = tuple(route["ready_receiver"])
    order = route["scan_order"]
    assert route["field_before_forward_scan"] == 0 and dst == (-1, -1, -1)
    accepted = []
    histories = {}
    for level in range(5):
        possible = []
        for word in plus_words:
            packet = tuple(1 - 2*b for b in word[1:])
            initial = packet, dst, 0, level
            out, path = relay(initial, order, contact, 4)
            back, _ = relay(out, reversed(order), contact, 4)
            assert back == initial
            possible.append(out[1] == packet)
            if possible[-1]:
                assert out == (dst, packet, 2, level-2)
                histories[str(packet.index(1)+1)] = [flux for flux,_ in path]
            else:
                assert out == initial
        assert len(set(possible)) == 1
        if possible[0]:
            accepted.append(level)
    assert accepted == [2,3,4]
    ratio = read(cfg["static_clock"])["new_thermal_ladder_ratio"]
    pay = sum(ratio**k for k in accepted) / sum(ratio**k for k in range(5))
    close(pay, read(cfg["route_results"])["static_fixture"]["packet_transferred"])

    # Prepare a balanced pair of addresses using a genuine 2009 exchange.
    test = turn(swaps[(1,2)], np.pi/4) @ code[:,0]
    shipped = plus.T @ anc0.T @ device @ anc0 @ test
    readout = turn(plus.T @ swaps[(1,2)] @ plus, np.pi/4)
    amp = readout @ shipped
    coherent = abs(amp[1])**2
    recorded = np.sum(abs(readout[1,:] * shipped)**2)
    close([coherent,recorded], [1,.5])
    trace_out = np.outer(shipped, shipped.conj())
    close(np.diag(trace_out).real, [.5,.5,0])
    a_err, t_err = cfg["local_phase_error_rad"], cfg["each_double_swap_angle_error_rad"]
    assert 0 <= a_err < np.pi/4 and 0 <= t_err < np.pi/8
    f_min = (1 + np.cos(2*a_err) * np.cos(4*t_err))/2
    return {
        "ports": birth["actual_C_ports"],
        "flag_site_one_based": 1,
        "exchange_blocks_dims": [1,2,3],
        "six_exchange_generator_block_traces": traces,
        "bare_negative_branch_distance_bound": "1/(3 sqrt(2))",
        "clean_path_controls": {"neutral_modes":2, "controlled_double_swaps":6,
                                "controlled_elementary_full_swaps":12,
                                "neutral_eigenphases":3, "addressed_charged_phase":1},
        "measured_flag_probabilities": [.5,.5],
        "coherent_target_success_given_code": 1,
        "source_herald_per_loaded_root": raw_rate,
        "lower_bound_flag_plus_probability_for_all_inputs": round(float(f_min),12),
        "joint_operator_norm_error_upper_bound": round(a_err+3*t_err,12),
        "accepted_initial_ladder_levels": accepted,
        "flux_after_the_three_slots_by_positive_leaf": histories,
        "terminal_flow_q_and_field_matter_ladder_energy_w": [2,1,1,-2],
        "conditional_delivery_per_code": round(pay,12),
        "whole_root_delivery": round(raw_rate*pay,12),
        "whole_root_delivery_if_only_postselect_positive": round(raw_rate*pay/2,12),
        "high_station_address_2_given_arrival_clean_or_recorded": [1,.5],
        "high_station_address_2_per_root_clean_or_recorded": [
            round(raw_rate*pay*float(v),12) for v in (coherent,recorded)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(read("inputs.json"))
    contents = (json.dumps(result, indent=2) + "\n").encode()
    target = HERE / "results.json"
    if args.check:
        if target.read_bytes() != contents:
            raise SystemExit("2012 stored results differ")
    else:
        target.write_bytes(contents)
    print("2012", hashlib.sha256(contents).hexdigest()[:12])
