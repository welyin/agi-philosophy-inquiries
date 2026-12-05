"""The full four-site stars, path payments, coherent loader and two-source page."""
import argparse
import hashlib
import json
from math import acos, cos, exp, pi, sin, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
I4 = np.eye(4)
I2 = np.eye(2)
SITE = I4.T
HUB = SITE[3]
S = np.array([1, 1, 1, 0]) / sqrt(3)


def outer(left, right):
    return np.outer(left, right.conj())


def tidy(x):
    return round(float(x), 10) or 0.0


def assert_equal(a, b):
    np.testing.assert_allclose(a, b, atol=2e-11, rtol=0)


def pulse(first, second, angle):
    plane = outer(first, first) + outer(second, second)
    exchange = outer(first, second) + outer(second, first)
    return I4 + (cos(angle) - 1) * plane - 1j * sin(angle) * exchange


def hub_phase(angle):
    return I4 + (np.exp(1j * angle) - 1) * outer(HUB, HUB)


def physical_edges():
    quantum = INPUT["single_link_bank_and_field_quantum_over_K"]
    masks = np.vstack([np.eye(3, dtype=int), np.zeros(3, dtype=int)])
    for sign in [-1, 1]:
        flux = sign * masks
        paid = quantum * (1 - masks)
        # Book the changes in charge relative to a charge originally at the hub.
        divergence = np.column_stack([flux, -flux.sum(axis=1)])
        assert_equal(divergence, sign * (I4 - HUB))
        assert_equal(quantum * flux**2 + paid, np.full((4, 3), quantum))
        for start in range(4):
            for finish in range(4):
                outward = flux[finish] - flux[start]
                retrace = flux[start] - flux[finish]
                assert_equal(outward + retrace, np.zeros(3))
    return {"two_initial_three_spoke_banks_over_K": 6 * quantum,
            "maximum_simultaneous_field_over_K": 2 * quantum,
            "maximum_links_traversed_per_star_between_two_sites": 2}


def pair_page():
    """Route two selected leaves to their respective hubs and unroute after rotation."""
    both_hubs = np.kron(outer(HUB, HUB), outer(HUB, HUB))
    combined = np.eye(32, dtype=complex)
    angles = np.array(INPUT["page_angles_in_units_of_pi"]) * pi
    operations = 0
    for a in range(3):
        for b in range(3):
            angle = angles[(a - b) % 3]
            if angle == 0:
                continue
            r = np.array([[cos(angle), -sin(angle)], [sin(angle), cos(angle)]])
            route = np.kron(np.kron(pulse(SITE[a], HUB, pi/2),
                                    pulse(SITE[b], HUB, pi/2)), I2)
            rotate = np.eye(32) + np.kron(both_hubs, r - I2)
            combined = (route.conj().T @ rotate @ route) @ combined
            operations += 1
    assert_equal(combined.conj().T @ combined, np.eye(32))
    for a in range(3):
        for b in range(3):
            locations = np.kron(SITE[a], SITE[b])
            angle = angles[(a - b) % 3]
            assert_equal(combined @ np.kron(locations, I2[0]),
                         np.kron(locations, [cos(angle), sin(angle)]))
    return combined, operations


def check_thermal_page(h, w, upper, gap, temperature):
    combined, operations = pair_page()
    dress = np.kron(np.kron(w, w), I2)
    write = dress @ combined @ dress.conj().T
    energy = np.kron(np.kron(h, I4) + np.kron(I4, h), I2)
    count_high = np.kron(np.kron(upper, I4) + np.kron(I4, upper), I2)
    momenta = [w @ np.append(np.exp(2j * pi * k * np.arange(3)/3)/sqrt(3), 0)
               for k in range(3)]
    by_sector = []
    for s in range(3):
        probabilities = []
        deltas = []
        for k in range(3):
            other = (s - k) % 3
            state = np.kron(np.kron(momenta[k], momenta[other]), I2[0])
            final = write @ state
            before = np.vdot(state, energy @ state).real
            assert_equal(before, -gap * (int(k == 0) + int(other == 0)))
            assert_equal(np.vdot(final, count_high @ final), 0)
            probabilities.append(exp(-before / temperature))
            deltas.append(np.vdot(final, energy @ final).real - before)
        by_sector.append(np.average(deltas, weights=probabilities))
    old = json.loads((HERE / INPUT["comparison_from"]).read_text(encoding="utf-8"))
    assert_equal(by_sector, old["minimum_per_hit_for_ideal_pages_in_each_sector"])
    return {"full_dimension_including_blank_page": 32,
            "nontrivial_coincidence_rotations": operations,
            "one_star_route_or_unroute_swaps_in_compiled_page": 4 * operations,
            "energy_change_over_K_per_accepted_sector": list(map(tidy, by_sector)),
            "upper_population_after_ideal_page_on_low_code": 0}


def run():
    assert INPUT["leaf_count"] == 3
    detuning = INPUT["hub_detuning_over_K"]
    hopping = sqrt(INPUT["squared_real_hopping_over_K_squared"])
    old = json.loads((HERE / INPUT["temperature_from"]).read_text(encoding="utf-8"))
    temperature = old["thermal_energy_over_K"]
    h = detuning * outer(HUB, HUB) + sqrt(3) * hopping * (
        outer(HUB, S) + outer(S, HUB))
    omega = sqrt(detuning**2 + 12 * hopping**2)
    gap = (omega - detuning)/2
    upper = detuning + gap
    theta = acos(sqrt(upper/omega))
    w = hub_phase(-pi/2) @ pulse(S, HUB, theta) @ hub_phase(pi/2)
    low = cos(theta) * S - sin(theta) * HUB
    high = sin(theta) * S + cos(theta) * HUB
    assert_equal(w @ S, low)
    assert_equal(w @ HUB, high)
    assert_equal(np.linalg.eigvalsh(h), [-gap, 0, 0, upper])
    assert_equal(w.conj().T @ h @ w, -gap * outer(S,S) + upper * outer(HUB,HUB))
    shift = np.roll(np.eye(3), 1, axis=0)
    assert_equal(-gap * outer(S,S)[:3,:3] + gap * np.eye(3),
                 gap/3 * (2*np.eye(3) - shift - shift.T))
    assert_equal(gap/3, old["one_hopping_over_K"])
    data = {}
    eig, vectors = np.linalg.eigh(h)
    halfperiod = (vectors*np.exp(-1j*pi*eig/omega)) @ vectors.conj().T
    for label, initial in {"one_leaf": SITE[0], "symmetric_leaves": S,
                           "dark_leaves": (SITE[0]-SITE[1])/sqrt(2)}.items():
        ideal = w @ initial
        leakage = abs(np.vdot(high, initial))**2
        excess = np.vdot(initial, h @ initial).real - np.vdot(ideal, h @ ideal).real
        assert_equal(omega * leakage, excess)
        assert_equal(abs(np.vdot(high,ideal)), 0)
        data[label] = {"upper_if_bare": tidy(leakage),
                       "excess_energy_over_K_if_bare": tidy(excess),
                       "hub_after_half_period_if_bare": tidy(abs((halfperiod@initial)[3])**2),
                       "hub_after_half_period_if_dressed": tidy(abs((halfperiod@ideal)[3])**2)}
    thermal_high = exp(-omega/temperature)/(1 + 2*exp(-gap/temperature) + exp(-omega/temperature))
    upper_probability_at_leaf = abs(np.vdot(SITE[0], high))**2
    return {"field_and_work": physical_edges(),
            "four_energies_over_K": list(map(tidy, eig)),
            "dressed_three_teeth_J_over_K": tidy(gap/3),
            "hub_hold_time_in_hbar_over_K": tidy(pi/omega),
            "resonant_loading_pulse_time_in_hbar_over_K": tidy(theta/(sqrt(3)*hopping)),
            "squared_high_overlap_symmetric_leaf": tidy(sin(theta)**2),
            "bare_vs_dressed": data,
            "two_independently_loaded_bare_leaves_at_least_one_upper": tidy(
                1-(1-upper_probability_at_leaf)**2),
            "full_Gibbs_upper_single_if_prepared": tidy(thermal_high),
            "full_independent_Gibbs_at_least_one_upper": tidy(1-(1-thermal_high)**2),
            "dressed_pair": check_thermal_page(h, w, outer(high,high), gap, temperature)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    verifying = parser.parse_args().check
    raw = (json.dumps(run(), indent=2, ensure_ascii=False) + "\n").encode()
    output = HERE / "results.json"
    if verifying:
        if output.read_bytes() != raw:
            raise ValueError("stored star spectrum, loader, payments or recoil changed")
    else:
        output.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
