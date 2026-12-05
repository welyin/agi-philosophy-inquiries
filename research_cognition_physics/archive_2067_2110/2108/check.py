"""Reconstruct the spin-independent, energy-paid breakup of occupied double wells."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def annihilation(mode):
    result = np.zeros((16, 16))
    mask = 1 << mode
    for state in range(16):
        if state & mask:
            sign = -1 if (state & (mask - 1)).bit_count() % 2 else 1
            result[state ^ mask, state] = sign
    return result


def evolve(hamiltonian, time_over_hbar):
    energies, modes = np.linalg.eigh(hamiltonian)
    return (modes * np.exp(-1j * energies * time_over_hbar)) @ modes.conj().T


def square_norm(vector):
    return float(np.vdot(vector, vector).real)


def batch(high_counts, efficiency):
    probabilities = [Fraction() for _ in high_counts]
    for high, weight in enumerate(high_counts):
        for splits in range(high + 1):
            probabilities[splits] += (weight * math.comb(high, splits)
                                      * efficiency**splits * (1-efficiency)**(high-splits))
    return [str(p) for p in probabilities]


def run():
    data = json.loads((HERE / "inputs.json").read_bytes())
    source = json.loads((HERE / data["kinetic_calibration"]).read_bytes())
    inventory = json.loads((HERE / data["inventory_readout"]).read_bytes())
    gap = source["tagged_kinetic"] - source["low_kinetic"]
    assert gap == source["stop_gap"] and data["double_wells"] == source["packet_count"]
    dimension = np.eye(16)
    dl, dr = dimension[:, 3], dimension[:, 12]
    singlet = (dimension[:, 9] - dimension[:, 6]) / math.sqrt(2)
    bright, dark = (dl + dr)/math.sqrt(2), (dl - dr)/math.sqrt(2)
    c = [annihilation(mode) for mode in range(4)]
    occupation = [a.T @ a for a in c]
    number = sum(occupation)
    left = occupation[0] + occupation[1]
    one_each = np.diag(((np.diag(left) == 1) & (np.diag(number) == 2)).astype(float))
    paired = np.outer(dl, dl) + np.outer(dr, dr)
    move = c[2].T @ c[0] + c[3].T @ c[1]
    channel = one_each @ (move + move.T) @ paired
    assert np.allclose(channel, 2*np.outer(singlet, bright))
    low, high = np.eye(2)
    pay = np.outer(low, high)
    g = data["g_in_energy_units"]
    vertex = g*np.kron(channel, pay)
    interaction = vertex + vertex.T
    bare = gap*(np.kron(one_each, np.eye(2)) + np.kron(dimension, np.outer(high, high)))
    spin_raise = c[0].T @ c[1] + c[2].T @ c[3]
    for conserved in (bare, np.kron(number, np.eye(2)), np.kron(spin_raise, np.eye(2))):
        assert np.allclose(conserved @ interaction, interaction @ conserved)
    separated = np.kron(one_each, np.eye(2))
    time = math.pi/(4*g)
    for fraction in np.linspace(0, 2, 25):
        pulse = evolve(interaction, fraction*time)
        for state, amplitude in ((dl, .5), (bright, 1), (dark, 0)):
            split = separated @ pulse @ np.kron(state, high)
            assert abs(square_norm(split) - amplitude*math.sin(2*g*fraction*time)**2) < 1e-12
            assert square_norm(separated @ pulse @ np.kron(state, low)) < 1e-14
    pulse = evolve(interaction, time)
    initial = np.kron(dl, high)
    after = pulse @ initial
    first = separated @ after
    failed = after - first
    local_phase = np.kron(np.diag(np.exp(.5j*math.pi*np.diag(left))), np.eye(2))
    second = separated @ pulse @ local_phase @ failed
    final_pair = np.kron(singlet, low)
    assert np.allclose(first, np.vdot(final_pair, first)*final_pair)
    assert np.allclose(second, np.vdot(final_pair, second)*final_pair)
    assert abs(square_norm(first)+square_norm(second)-1) < 1e-12
    assert np.allclose(bare @ local_phase, local_phase @ bare)
    phase_holdout = []
    for phi in (0, math.pi/3, math.pi/2, 2*math.pi/3, math.pi):
        phase = np.kron(np.diag(np.exp(.5j*phi*np.diag(left))), np.eye(2))
        late = separated @ pulse @ phase @ failed
        total = square_norm(first) + square_norm(late)
        assert abs(total - (1 + math.sin(phi/2)**2)/2) < 1e-12
        phase_holdout.append(round(total, 10))
    assert np.allclose(pulse.conj().T @ final_pair, 1j*np.kron(bright, high))
    singlet_schmidt = np.array([[0, 1], [-1, 0]])/math.sqrt(2)
    assert np.allclose(singlet_schmidt @ singlet_schmidt.T, np.eye(2)/2)
    observed = {}
    for source_name in ("fixed_kinetic_offsets", "enabled_two_packet_kinetic_exchange"):
        readings = inventory[source_name]
        high_counts = [Fraction(p) for p in readings["kinetic_high_count_0_1_2_from_two_meters"]]
        assert sum(high_counts) == 1
        observed[source_name] = {
            "one_pulse_distribution_0_1_2_split_wells": batch(high_counts, Fraction(1, 2)),
            "retry_distribution_0_1_2_split_wells": batch(high_counts, Fraction(1)),
            "mean_material_carriers_at_separate_addresses_one_pulse":
                str(sum(i*p for i, p in enumerate(high_counts))),
            "mean_material_carriers_at_separate_addresses_after_retry":
                str(2*sum(i*p for i, p in enumerate(high_counts)))
        }
    return {"N_atoms_per_double_well": data["additional_atoms_per_well_pair"],
            "source_energy_per_split_in_model_units": gap,
            "singlet_left_spin_purity": .5,
            "high_localized_success_first_late": [round(square_norm(first), 10),
                                                   round(square_norm(second), 10)],
            "total_at_relative_retry_phase_0_pi3_pi2_2pi3_pi": phase_holdout,
            "low_localized_success": 0, "max_simultaneously_paid_wells_in_inventory": 2,
            "source_energy_needed_to_restore_two_paid_packets_with_both_pairs_kept": 2*gap,
            "batch_tests": observed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    dest = HERE / "results.json"
    payload = (json.dumps(run(), indent=2)+"\n").encode()
    if parser.parse_args().check:
        if dest.read_bytes() != payload:
            raise ValueError("Breakup or source account changed")
    else:
        dest.write_bytes(payload)
    print("2108 occupied double wells and returned packets", hashlib.sha256(payload).hexdigest()[:12])
