"""Finite, energy-resolved instrument and the Bell test of its published pages."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 11) + 0.0
    return value


def gates(theta):
    states = list(itertools.product((12, 14, 15), range(2), range(2)))
    energies = np.diag([h + a + 2*b for h, a, b in states])
    ident = np.eye(len(states), dtype=complex)
    swap, half, echo, charge = (ident.copy() for _ in range(4))
    for b in range(2):
        l, r = (states.index(x) for x in ((15, 0, b), (14, 1, b)))
        swap[[l, r]] = swap[[r, l]]
    for a in range(2):
        l, r = (states.index(x) for x in ((14, a, 0), (12, a, 1)))
        half[l, l] = half[r, r] = math.cos(theta/2)
        half[l, r] = half[r, l] = -1j*math.sin(theta/2)
    for n, (h, a, b) in enumerate(states):
        echo[n, n] = -1 if h == 14 and a == 0 else 1
        charge[n, n] = (-1)**a
    positive = swap.conj().T @ echo @ half @ echo @ half @ swap
    negative = charge @ positive @ charge
    l, r = (states.index(x) for x in ((15, 0, 0), (12, 1, 1)))
    for sign, gate in ((1, positive), (-1, negative)):
        target = ident.copy()
        target[l, l] = target[r, r] = math.cos(theta)
        target[l, r] = target[r, l] = -1j * sign * math.sin(theta)
        assert np.allclose(gate, target)
    for unitary in (swap, half, echo, charge, positive, negative):
        assert np.allclose(unitary.conj().T @ unitary, ident)
        assert np.allclose(unitary @ energies, energies @ unitary)
    no_echo = swap.conj().T @ half @ half @ swap
    leak = abs(no_echo[states.index((14, 0, 0)), states.index((12, 0, 1))])**2
    assert np.isclose(leak, math.sin(theta)**2)
    return states, positive, negative, leak


def instrument(states, up, down, pa, pb, correlation, thermometer):
    initial = [1-pa-pb+correlation, pb-correlation, pa-correlation, correlation]
    output = np.zeros(4)
    jumps = dict.fromkeys((-1, 0, 1), 0.0)
    pages = {name: {} for name in ("none", "final_a", "final_b", "both_final", "xor")}
    probe_moves = 0.0
    probe_moves_and_bell_fails = 0.0
    for col, (h, a, b) in enumerate(states):
        prior = 0 if h == 14 else initial[2*a+b]/2
        for row, (hf, af, bf) in enumerate(states):
            first, second = up[row, col], down[row, col]
            weight = prior * (abs(first)**2 + abs(second)**2)/2
            if weight < 1e-15:
                continue
            step = af-a
            assert step == bf-b and hf-h == -3*step
            output[2*af+bf] += weight
            jumps[step] += weight
            labels = (0, af, bf, (af, bf), abs(step))
            # Bell overlap with each of the two Pauli-corrected outputs.
            overlaps = prior*np.array([abs(first+second)**2, abs(first-second)**2])/4
            move_given_state = {(0, 1): 1-thermometer, (1, 0): thermometer}.get((af, bf), 0.0)
            probe_moves += weight*move_given_state
            probe_moves_and_bell_fails += overlaps[1]*move_given_state
            for key, page in zip(pages, labels):
                pages[key].setdefault(page, np.zeros(2))[:] += overlaps
    assert np.isclose(sum(output), 1)
    fidelities = {name: sum(max(v) for v in record.values()) for name, record in pages.items()}
    probe = output[1]*(1-thermometer)-output[2]*thermometer
    assert np.isclose(probe_moves_and_bell_fails, 0)
    return {
        "output_00_01_10_11": output.tolist(),
        "prob_down_stay_up": list(jumps.values()),
        "marginal_high_a_b": [output[2]+output[3], output[1]+output[3]],
        "unit_gap_probe_net_high_on_dark_pair": probe,
        "probe_moves_and_uncorrected_bell_fails": probe_moves_and_bell_fails,
        "probe_moves_either_direction": probe_moves,
        "same_joint_with_independent_phase_error": probe_moves*(1-fidelities["none"]),
        "final_connected_occupation": output[3]-(output[2]+output[3])*(output[1]+output[3]),
        "optimal_bell_by_readable_page": fidelities,
    }


def result():
    cfg = load(HERE / "inputs.json")
    source = load(HERE.parent / "2249" / "inputs.json")
    old = load(HERE.parent / "2249" / "results.json")
    assert source["after_two_transactions"] == {"rotor": 1, "work": 2, "receiver": 15, "gauss": 0}
    assert source["thermal_alternative"]["rotor"] == 2 and source["thermal_alternative"]["receiver"] == 12
    store = cfg["same_33_level_store"]
    assert (store["pair_low"], store["transit"], store["pair_high"]) == (12, 14, 15)
    assert cfg["recipient_gaps"] == [1, 2] and store["levels"] == 33
    src = cfg["old_supply"]
    def thermal_bin(count, level):
        ratio = src["geometric_ratio"]
        return ratio**level*(1-ratio)/(1-ratio**count)
    ready = src["rotor_ready"]*src["tree_ready"]*thermal_bin(src["work_levels"],src["work_initial"])*thermal_bin(src["receipt_levels"],src["receipt_initial"])
    assert abs(ready-old["source_joint_fraction"]) < 1e-11
    prep = cfg["fair_source_preparation"]
    assert prep["rotor_low"]**2+15 == prep["rotor_high"]**2+12
    assert np.isclose(math.sin(math.pi*prep["half_pulse_angle_over_pi"])**2, 0.5)
    x = cfg["initial_thermal_odds_for_unit_gap"]
    pa, pb = x/(1+x), x*x/(1+x*x)
    d = pa-pb
    roots = np.roots([d, 1+d, d-1, d])
    physical = sorted(float(z.real) for z in roots if abs(z.imag)<1e-12 and 0<z.real<=1)
    assert len(physical) == 2 and np.isclose(physical[0], x)
    y = physical[1]
    probe = y/(1+y)
    gain = probe-pa
    jump = 2*gain/(1-pa-pb)
    theta = math.asin(math.sqrt(jump))
    states, plus, minus, leak = gates(theta)
    def run(c):
        row = instrument(states, plus, minus, pa, pb, c, probe)
        assert np.allclose(row["marginal_high_a_b"], [probe, y*y/(1+y*y)])
        f = (1-pa-pb+2*c)*jump/2
        assert np.allclose(list(row["optimal_bell_by_readable_page"].values()),[1-f,1-pa,1-pb,1-c,1])
        return row
    # Endpoints suffice for the linear-in-c dark signal. Sweep also checks the fixed decision rule.
    for c in np.linspace(0,pb,31):
        run(c)
    prod = run(pa*pb)
    return clean({
        "conditional_on_old_ready_plus_new_independently_prepared_ports": True,
        "old_ready_fraction_only": ready,
        "initial_high_a_b": [pa,pb], "positive_temperature_odds_solutions": physical,
        "inverse_temperatures_in_units_of_inverse_gap": [-math.log(x),-math.log(y)],
        "pulse_angle_radian": theta, "calibrated_end_to_end_jump_probability": jump,
        "uncompensated_dark_endpoint_leak": leak, "net_quanta_per_recipient": gain,
        "mean_energy_into_a_b_and_from_bank_in_gap_units": [gain,2*gain,3*gain],
        "product_input": prod,
        "correlated_diagonal_endpoints": [run(0),run(pb)],
        "source_fraction_times_jump_given_new_ports_ready": ready*(1-prod["prob_down_stay_up"][1]),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = (json.dumps(result(), ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode("utf-8")
    destination = HERE / "results.json"
    if args.check:
        assert destination.read_bytes() == output, "recorded numbers differ"
    else:
        destination.write_bytes(output)
    print("2253", hashlib.sha256(output).hexdigest()[:12])
