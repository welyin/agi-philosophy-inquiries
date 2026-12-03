"""Finite energy-cell and reservoir replay of the intermediate calorimeter check."""

import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


G = 1 / (2 * np.sqrt(3))
HALF = np.pi / (4 * G)
HOT = 1 / 4
RIGHT = 1 / 3
SECTORS = [(4, 3 / 5), (3, 2 / 5)]


def propagator(h, time):
    energy, basis = np.linalg.eigh(h)
    return (basis * np.exp(-1j * time * energy)) @ basis.conj().T


def material(gap, lifted):
    states = list(itertools.product((0, 1), (0, 1), range(3) if lifted else (0,)))
    bare = np.array([gap * x + 4 * b for x, b, w in states])
    complete = bare + [w for x, b, w in states]
    exchange = np.zeros((len(states), len(states)))
    for i, (x, b, w) in enumerate(states):
        for j, (y, c, v) in enumerate(states):
            if x + b == 1 and (x, b) == (c, y) and x != y:
                if not lifted or complete[i] == complete[j]:
                    exchange[i, j] = G
    half = propagator(np.diag(bare) + exchange, HALF)
    if lifted:
        assert np.max(np.abs(half @ np.diag(complete) - np.diag(complete) @ half)) < 5e-13
    return states, exchange, half


def scan(gap, observe, lifted):
    states, interaction, half = material(gap, lifted)
    initial_w = 1 if lifted else 0
    records = defaultdict(float)
    read_work = stop_work = 0.0
    for x, b in itertools.product((0, 1), repeat=2):
        prob = (RIGHT if x else 1 - RIGHT) * (HOT if b else 1 - HOT)
        midpoint = half[:, states.index((x, b, initial_w))]
        mids = (0, 1) if observe else (-1,)
        if not lifted and observe:
            read_work -= prob * np.vdot(midpoint, interaction @ midpoint).real
        for flag in mids:
            gated = midpoint * np.array([flag < 0 or j == flag for i, j, w in states])
            final = half @ gated
            if not lifted:
                stop_work -= prob * np.vdot(final, interaction @ final).real
            for amplitude, (y, c, w) in zip(final, states):
                weight = abs(amplitude)**2 * prob
                if weight < 1e-14:
                    continue
                assert x + b == y + c
                # Work supplied by the initially middle cell, or the equivalent
                # net bare-energy difference in the externally switched model.
                work = gap * (y - x) + 4 * (c - b)
                if lifted:
                    assert work == initial_w - w
                records[(x, b, flag, c, work)] += weight
    assert abs(sum(records.values()) - 1) < 2e-13
    return records, read_work, stop_work


def pool(tables, work_visible):
    result = defaultdict(float)
    for key, value in tables.items():
        result[key if work_visible else key[:-1]] += value
    return result


def moment(table, function):
    return sum(v * function(*key) for key, v in table.items())


def compare(observe):
    sector_tables = []
    mean_at_read = mean_at_stop = 0.0
    combined = defaultdict(float)
    for gap, sector_weight in SECTORS:
        orig, step1, step2 = scan(gap, observe, False)
        paid, _, _ = scan(gap, observe, True)
        assert set(orig) == set(paid)
        assert all(abs(orig[k] - paid[k]) < 2e-13 for k in orig)
        mean_at_read += step1 * sector_weight
        mean_at_stop += step2 * sector_weight
        sector_tables.append(paid)
        for key, value in paid.items():
            combined[key] += value * sector_weight
    heat = moment(combined, lambda x, b, f, c, w: 4*(c-b))
    work = moment(combined, lambda x, b, f, c, w: w)
    plus = moment(combined, lambda x, b, f, c, w: w == 1)
    minus = moment(combined, lambda x, b, f, c, w: w == -1)
    changed = moment(combined, lambda x, b, f, c, w: c != b)
    assert abs(work - mean_at_read - mean_at_stop) < 1e-13
    partner = {}
    for show_work, name in [(True, "with_final_work"), (False, "without_final_work")]:
        a, d = [pool(t, show_work) for t in sector_tables]
        affinity = sum(np.sqrt(v * d.get(k, 0)) for k, v in a.items())
        bound = (3/5)**2 + (2/5)**2 + 2*(3/5)*(2/5)*affinity
        partner[name] = {"classical_record_affinity": round(float(affinity), 12),
                         "external_sector_partner_return_upper": round(float(bound), 12)}
    values = [heat, work, plus, minus, changed, mean_at_read, mean_at_stop]
    expected = ([3/20, 1/80, 3/80, 1/40, 3/16, 1/120, 1/240] if observe
                else [1/5, 0, 0, 0, 1/4, 0, 0])
    np.testing.assert_allclose(values, expected, atol=1e-13)
    assert abs(partner["with_final_work"]["external_sector_partner_return_upper"]
               - (.9 if observe else .8)) < 2e-12
    return {"mean_heat_to_thermal_cell_in_Delta": round(heat, 12),
            "mean_complete_bare_energy_gain_in_Delta": round(work, 12),
            "signed_work_probabilities_minus_zero_plus":
                [round(minus, 12), round(1-minus-plus, 12), round(plus, 12)],
            "heat_change_per_equipped_start": round(changed, 12),
            "externally_switched_mean_read_and_stop_work_in_Delta":
                [round(mean_at_read, 12), round(mean_at_stop, 12)],
            "fraction_of_heat_changes_with_nonzero_work": round((plus+minus)/changed, 12),
            "partner": partner}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = {"round": 2506, "unread_half_window": compare(False),
               "measured_half_window": compare(True), "paid_ladder_initial_and_max": [1, 2],
               "conditional_flip_probabilities_resonant_detuned":
                   {"first_half": [0.5, 0.25], "full_coherent": [1, 0],
                    "full_with_midpoint_meter": [0.5, 0.375]}}
    encoded = (json.dumps(results, indent=2, sort_keys=True) + "\n").encode("utf-8")
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        if json.loads(target.read_bytes()) != json.loads(encoded):
            raise SystemExit("independent replay mismatch")
    else:
        target.write_bytes(encoded)
    print("2506 independent", hashlib.sha256(encoded).hexdigest()[:12])
