"""Follow the same charged receiver from its public energy record to two stations."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def flag_law(slots, occupied):
    odd_prefix = (1 - (1 - 2 * occupied) ** (slots - 1)) / 2
    return np.array([
        [(1-occupied)*(1-odd_prefix), occupied*odd_prefix],
        [(1-occupied)*odd_prefix, occupied*(1-odd_prefix)],
    ])


def enumerate_holdout(slots, occupied, initial):
    flags = np.zeros((2, 2))
    endpoint = np.zeros((3, 2))
    for old, *path in itertools.product((0, 1), repeat=slots+1):
        probability = initial if old else 1-initial
        for n in path:
            probability *= occupied if n else 1-occupied
        parity, last = sum(path) % 2, path[-1]
        flags[parity, last] += probability
        endpoint[last-old+1, last] += probability
    assert np.allclose(flags, flag_law(slots, occupied))
    return flags, endpoint


def physical_cycle(a, b, initial, registered):
    level = CFG["carrier_energy_in_gap_units"]
    charge = CFG["carrier_charge"]
    base = CFG["ground_occupancy_energy_common"]
    strength = CFG["link_energy_per_flux_squared"]
    work = [CFG["initial_local_energy_stock"]] * 2
    stock = [CFG["initial_local_charge_stock"]] * 2
    tow = CFG["initial_transport_stock"]
    address, flux, location = initial, 0, 0
    totals = []

    def inspect():
        qa = stock[0] + (charge[address] if location == 0 else 0)
        qb = stock[1] + (charge[address] if location == 1 else 0)
        energy = base + level[address] + sum(work) + tow + strength*flux**2
        totals.append((energy, qa-flux, qb+flux))
        assert all(0 <= w <= 4 for w in work) and 0 <= tow <= 1
        assert all(q in (-2, 0, 2) for q in stock)

    def shift(offset):
        nonlocal address
        target = (address + offset) % 3
        stock[location] += charge[address] - charge[target]
        work[location] += level[address] - level[target]
        address = target
        inspect()

    inspect()
    shift(a-registered)
    flux, location = -charge[address], 1
    tow -= strength*flux**2
    inspect()
    shift(-b)
    bright = address == 0
    shift(b)
    tow += strength*flux**2
    flux, location = 0, 0
    inspect()
    shift(registered-a)
    assert all(x == totals[0] for x in totals)
    assert address == initial and work == [2,2] and stock == [0,0] and tow == 1
    return np.exp(1j*CFG["exposure_phase_rad"]*bright)


def held_phase_fidelity(theta, wrong):
    target = np.array([np.exp(1j*theta), 1])/np.sqrt(2)
    wrong_state = np.array([1, np.exp(1j*theta)])/np.sqrt(2)
    value = (1-wrong) + wrong*abs(np.vdot(target, wrong_state))**2
    assert np.isclose(value, 1-wrong*math.sin(theta)**2)
    return float(value)


def entropy(probabilities):
    return -sum(x * math.log2(x) for x in probabilities if x > 0)


def check():
    route = json.loads((HERE / CFG["original_comparator"]).read_bytes())
    receiver = json.loads((HERE / CFG["original_receiver"]).read_bytes())
    u = np.sqrt(route["p0_ten_times_then_return"])
    v = np.sqrt(route["p1_ten_times_then_return"])
    u, v = u/np.linalg.norm(u), v/np.linalg.norm(v)
    probability = np.linalg.norm(u-v)**2/4
    slots, theta = route["slots"], CFG["exposure_phase_rad"]
    h = CFG["holdout"]
    assert np.isclose(h["initial_receiver_excitation"], receiver["short_control"]["initial_excitation"])
    assert np.isclose(h["difference_rail_probability"], receiver["short_control"]["selected_occupation"])
    counts, net = enumerate_holdout(h["slots"], h["difference_rail_probability"], h["initial_receiver_excitation"])
    original = flag_law(slots, probability)
    checks = 0
    for a, b, n in itertools.product(range(3), range(3), range(2)):
        actual = physical_cycle(a, b, n, n)
        assert abs(actual-np.exp(1j*theta*(a==b))) < 1e-12
        checks += 1
    # Use a common state with an old partner, preserving both public receipts.
    for parity, n in itertools.product(range(2), repeat=2):
        old = np.array([[1, 0.4j], [0.3-0.2j, 0.7]], dtype=complex)
        old /= np.linalg.norm(old)
        decoded = old.copy()
        decoded[1] *= (-1)**parity       # prior heat-induced phase
        decoded[1] *= (-1)**parity       # feedback using the same public page
        for k in range(2):
            phases = [physical_cycle(t, (t+k)%3, n, n) for t in range(3)]
            assert np.allclose(phases, np.exp(1j*theta*(k==0)))
            decoded[k] *= phases[0]
        assert np.allclose(decoded, np.diag([np.exp(1j*theta),1])@old)
    wrong = net[1,1]/sum(net[1])
    assert np.isclose(wrong, 0.25)
    for k in range(2):
        bad = [physical_cycle(t, (t+k)%3, 1, 0) for t in range(3)]
        assert np.allclose(bad, np.exp(1j*theta*(k==1)))
    out = {
        "rounded_archived_rail_table_difference_probability": round(float(probability), 12),
        "public_flags_rows_parity_columns_final_occupation_4096": original.round(11).tolist(),
        "all_four_public_flags_positive": bool(np.all(original>0)),
        "flag_entropy_bits_per_independent_archived_batch": round(entropy(original.flat), 8),
        "tested_all_station_addresses_and_original_levels": checks,
        "each_cycle_preserves_both_gauss_values_and_closed_bare_energy_each_step": True,
        "holdout_public_flag_probabilities": counts.round(9).tolist(),
        "holdout_net_change_minus_zero_plus_by_final_occupation": net.round(9).tolist(),
        "holdout_wrong_polarity_given_no_net_change_assume_empty": round(float(wrong), 9),
        "holdout_source_phase_bell_at_pi_over_2_with_net_zero_only": round(held_phase_fidelity(np.pi/2, wrong), 9),
        "holdout_source_phase_bell_with_actual_final_flag": 1,
    }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(check(), indent=2) + "\n").encode("utf8")
    path = HERE / "results.json"
    if args.check:
        if path.read_bytes() != payload:
            raise ValueError("Saved receiver-to-messenger results differ")
    else:
        path.write_bytes(payload)
    print("2478", hashlib.sha256(payload).hexdigest()[:12])
