"""Round 2421: keep the old bus partner while auditing the three real exchanges."""
import argparse
import cmath
from collections import defaultdict
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path


def deliver(old_bus, new_parcel, minus):
    bus, source, target = old_bus, new_parcel, 0
    initial = bus.bit_count()
    bus, source = source, bus
    first = bus.bit_count()
    sign = -1 if minus and bus & 2 else 1
    bus, target = target, bus
    middle = bus.bit_count()
    bus, source = source, bus
    last = bus.bit_count()
    assert (bus, source, target) == (old_bus, 0, new_parcel)
    assert (3 ^ old_bus).bit_count() + last == 2
    assert (3 ^ new_parcel).bit_count() + target.bit_count() == 2
    return (first - initial, middle - first, last - middle), sign


def check_counter(rows, meter):
    branches = defaultdict(list)
    for old, parcel, current, sign in rows:
        branches[meter(current)].append((old, parcel, sign))
    # On the old bus, each sharp audit result projects onto a known coordinate subspace.
    sizes = [len({old for old, parcel, sign in group}) for group in branches.values()]
    assert sum(sizes) == 4
    return sorted(sizes), sum((Fraction(d, 4) ** 2 for d in sizes), Fraction(0))


def run():
    packets = []
    for minus in (False, True):
        rows = []
        for old, parcel in itertools.product(range(4), (1, 2)):
            current, sign = deliver(old, parcel, minus)
            j = old.bit_count()
            assert current == (1 - j, -1, j)
            assert sign == (-1 if minus and parcel == 2 else 1)
            rows.append((old, parcel, current, sign))
        packets.append(rows)
    tests = {
        "net_and_middle": lambda d: (sum(d), d[1]),
        "first_or_last_mod_two": lambda d: d[2] % 2,
        "individually_published_currents": lambda d: d,
    }
    output = {}
    for name, meter in tests.items():
        sizes, value = check_counter(packets[0], meter)
        assert check_counter(packets[1], meter) == (sizes, value)
        output[name] = {"old_code_ranks": sizes, "max_old_Bell_fraction": str(value)}
    assert output["individually_published_currents"]["max_old_Bell_fraction"] == "3/8"
    for coeff in itertools.product(range(-2, 3), repeat=3):
        def linear(d):
            return sum(a * b for a, b in zip(coeff, d))
        _, retained = check_counter(packets[0], linear)
        assert (retained == 1) == (coeff[0] == coeff[2])
    # Two coherent thirds registers store (1-j,j) modulo three. Measure their
    # Fourier bases and correct the restored bus's number-dependent phase.
    max_error = 0.0
    for r, s in itertools.product(range(3), repeat=2):
        amplitudes = []
        for old in range(4):
            j = old.bit_count()
            recorded_phase = cmath.exp(-2j * math.pi * (r * ((1 - j) % 3) + s * j) / 3)
            correct = cmath.exp(2j * math.pi * (s - r) * j / 3)
            amplitudes.append(recorded_phase * correct / 3)
        max_error = max(max_error, max(abs(x - amplitudes[0]) for x in amplitudes))
        assert abs(abs(amplitudes[0]) ** 2 - 1 / 9) < 1e-14
    assert max_error < 1e-14
    initial_weights = {"positive": Fraction(1428, 38092), "negative": Fraction(420, 38092)}
    return {
        "scope": "paid same bus, separately prepared fixed-total partners, one delivered excitation",
        "three_currents_by_initial_bus_number": {str(j): [1-j, -1, j] for j in range(3)},
        "independent_initial_bus_energy_ranks": [1, 2, 1],
        "real_sharp_counter_examples": output,
        "linear_counters_checked_including_zero": 125,
        "coherent_qutrit_meter_erase": {"number_outcomes": 9, "each_outcome": "1/9",
                                       "all_outcomes_old_Bell_fraction": "1"},
        "all_six_face_preparations_joint": {
            sign: {"hot_return_recoil_signed_new_Bell": str(w),
                   "also_old_Bell_all_leg_receipts_read": str(w * Fraction(3, 8)),
                   "also_old_Bell_only_net_and_middle_read": str(w)}
            for sign, w in initial_weights.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    payload = (json.dumps(run(), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if args.check:
        if path.read_bytes() != payload:
            raise SystemExit("2421 independent results differ")
    else:
        with path.open("xb") as out:
            out.write(payload)
    print("2421 independent", hashlib.sha256(payload).hexdigest()[:12])
