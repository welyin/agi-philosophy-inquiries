"""Check temporary energy-address storage, full delivery and rare zero-heat cases."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TRACK_CHARGE = (-1, 1, 1)
CHARGE_SHELVES = (-2, 0, 2)
LABELS = list(itertools.product(range(3), range(5), CHARGE_SHELVES,
                               range(5), CHARGE_SHELVES, range(2)))
INDEX = {label: i for i, label in enumerate(LABELS)}
ENERGY = np.asarray([d + s + t + r for d, s, z, t, w, r in LABELS])
CHARGE = np.asarray([TRACK_CHARGE[d] + z + w + TRACK_CHARGE[r]
                     for d, s, z, t, w, r in LABELS])


def conserving_permutation(transform):
    target = np.asarray([INDEX[transform(*label)] for label in LABELS])
    assert len(set(target)) == len(target)
    assert np.array_equal(ENERGY, ENERGY[target])
    assert np.array_equal(CHARGE, CHARGE[target])
    return target


def store_old(d, s, z, remote, w, partner):
    if (d, s, z) == (1, 2, 0):
        return 0, 3, 2, remote, w, partner
    if (d, s, z) == (0, 3, 2):
        return 1, 2, 0, remote, w, partner
    return d, s, z, remote, w, partner


def drive(shift, bank):
    def transform(d, s, z, remote, w, partner):
        local = s if bank == "source" else remote
        charge = z if bank == "source" else w
        if d + local not in (2, 3, 4) or TRACK_CHARGE[d] + charge not in (-1, 1):
            return d, s, z, remote, w, partner
        end = (d + shift) % 3
        balance = local + d - end
        charged_balance = charge + TRACK_CHARGE[d] - TRACK_CHARGE[end]
        if bank == "source":
            return end, balance, charged_balance, remote, w, partner
        return end, s, z, balance, charged_balance, partner

    return conserving_permutation(transform)


def apply(permutation, vector):
    result = np.empty_like(vector)
    result[permutation] = vector
    return result


def complete_paths():
    indices = [INDEX[(d, 2, 0, 2, 0, 1 - d)] for d in (0, 1)]
    basis = np.zeros((len(LABELS), 2), dtype=complex)
    basis[indices, np.arange(2)] = 1
    exchange = conserving_permutation(store_old)
    stored = apply(exchange, basis)
    assert np.argmax(abs(stored[:, 0])) == INDEX[(0, 2, 0, 2, 0, 1)]
    assert np.argmax(abs(stored[:, 1])) == INDEX[(0, 3, 2, 2, 0, 0)]
    source_zero = np.asarray([s == 2 for d, s, z, remote, w, partner in LABELS])
    root = np.ones(2) / math.sqrt(2)
    original = basis @ root
    exposure = np.asarray([np.exp(-.64j) if d == 0 else 1 for d, *_ in LABELS])
    max_error = 0.
    min_bell = 1.
    max_bell = 0.
    for a, b in itertools.product(range(3), repeat=2):
        out = drive(a, "source")
        station = drive(-b, "remote")
        encoded = apply(station, apply(out, stored))
        emitted = np.flatnonzero(np.any(abs(encoded) > 0, axis=1))
        assert {LABELS[i][0] for i in emitted} == {(a - b) % 3}

        def finish(stored_branch):
            at_source = apply(station, apply(out, stored_branch))
            phase = exposure[:, None] if at_source.ndim == 2 else exposure
            after = apply(np.argsort(station), phase * at_source)
            return apply(exchange, apply(np.argsort(out), after))

        end = finish(stored)
        target = np.exp(-.64j) if a == b else 1.
        max_error = max(max_error, float(np.max(abs(end - target * basis))))
        initial_vector = stored @ root
        returning = [finish(initial_vector * mask) for mask in (source_zero, ~source_zero)]
        bell = sum(abs(np.vdot(original, branch)) ** 2 for branch in returning)
        for branch in returning:
            support = [LABELS[i] for i in np.flatnonzero(abs(branch) > 1e-12)]
            assert all(s == remote == 2 and z == w == 0
                       for d, s, z, remote, w, partner in support)
        min_bell = min(min_bell, float(bell))
        max_bell = max(max_bell, float(bell))
    assert max_error < 1e-13 and abs(min_bell - .5) < 1e-13 and abs(max_bell - .5) < 1e-13
    return {"branches": 9, "states_permutation_verified": len(LABELS),
            "old_support_dimension": 2, "bank_levels_at_each_station": 5,
            "charge_grading_of_tracks": list(TRACK_CHARGE),
            "bank_charge_shelves_at_each_station": list(CHARGE_SHELVES),
            "returned_channel_max_amplitude_error": round(max_error, 13),
            "old_bell_recovery_unread_bank": 1.0,
            "old_bell_recovery_with_intermediate_bank_energy_receipt": round(min_bell, 12),
            "both_banks_end_at_initial_energy_for_either_read_policy": True}


def exact_capacity():
    rows = []
    for r, s, m in [(2, 1, 1), (2, 2, 1), (2, 2, 2), (3, 3, 2), (4, 3, 2), (7, 7, 1)]:
        k = math.ceil(r * m / s)
        codes = []
        for a in range(3):
            slots = {(a * k + j // s, j % s) for j in range(r * m)}
            assert len(slots) == r * m
            codes.append({slot for slot, _ in slots})
        assert all(len(code) == k for code in codes)
        assert all(x.isdisjoint(y) for x, y in itertools.combinations(codes, 2))
        rows.append({"old_rank": r, "local_store_dimension": s, "initial_local_rank": m,
                     "min_messenger_dimension": max(r, 3 * k), "min_bright_rank": k})
    return rows


def calibrated_misses():
    original = json.loads((HERE.parent / "2475" / "results.json").read_text(encoding="utf-8"))
    pairs = [original[key] for key in original if key.startswith(("p0_ten", "p1_ten"))]
    assert len(pairs) == 2
    v0, v1 = [np.sqrt(np.asarray(item, dtype=float) / sum(item)) for item in pairs]
    assert abs(np.linalg.norm(v0) - 1) < 1e-13 and abs(np.linalg.norm(v1) - 1) < 1e-13
    # The squared distance is better conditioned than 1 minus an almost-unit overlap.
    b = float(np.dot(v0 - v1, v0 - v1) / 4)
    p = .25
    zero = (1 - p) * (1 - b) + p * b
    rare = p * b / zero
    bright = np.array([[(1 - rare) * (a == v) + rare * ((1 + a - v) % 3 == 0)
                        for v in range(3)] for a in range(3)])
    assert np.allclose(bright.sum(axis=1), 1)
    assert np.allclose(np.diag(bright), 1 - rare)
    return {"initial_thermal_excited": p, "per_record_difference_population": round(b, 15),
            "zero_net_heat_probability_all_starts": round(zero, 15),
            "rare_final_one_conditional_on_zero_heat": round(rare, 15),
            "equal_input_false_negative_minimum_one_bright_track_no_storage": round(rare, 15),
            "conditional_bright_probabilities_rows_a_columns_b": np.round(bright, 12).tolist(),
            "conditional_tests_for_95pct_chance_to_see_rare_history": math.ceil(
                math.log(.05) / math.log1p(-rare))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    payload = {"round": 2478, "status": "conditional_model",
               "capacity": exact_capacity(), "finite_energy_device": complete_paths(),
               "calibrated_zero_net_flag": calibrated_misses()}
    result = HERE / "independent_results.json"
    raw = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if check:
        assert json.loads(result.read_text(encoding="utf-8")) == payload, "saved result differs"
    else:
        result.write_text(raw, encoding="utf-8")
    print("2478 independent", hashlib.sha256(raw.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
