"""Closed charge routes, finite local work banks, and out-of-route cut tests."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path


def route(m, d, length, laps, sign, unseen_gap=False):
    """Integrate each material hop. Integer work counters use half an energy unit."""
    flux = [0] * length
    positions = [0] * m
    population = [m] + [0] * (length - 1)
    # Stationary opposite partners all stay at 0, including during the windings.
    def field_twice(edge, n):
        extra = 2 * max(0, abs(n) - 63) ** 2 if unseen_gap and edge >= d else 0
        return n * n + extra

    capacity = [field_twice(i, m if i < d else laps) for i in range(length)]
    bank = capacity.copy()
    initial_total = sum(bank)

    def hop(carrier, direction):
        start = positions[carrier]
        end = (start + direction) % length
        edge = start if direction == 1 else end
        old = flux[edge]
        new = old + sign * direction
        bank[edge] += field_twice(edge, old) - field_twice(edge, new)
        flux[edge] = new
        positions[carrier] = end
        population[start] -= 1
        population[end] += 1
        assert 0 <= bank[edge] <= capacity[edge]
        for i, count in enumerate(population):
            assert flux[i-1] - flux[i] == sign * (count - (m if i == 0 else 0))
        assert sum(bank) + sum(field_twice(i, n) for i, n in enumerate(flux)) == initial_total

    for carrier in range(m):
        for _ in range(d):
            hop(carrier, 1)
    at_delivery = bank.copy()
    work_twice = []
    for _ in range(laps):
        before = sum(bank)
        for _ in range(length):
            hop(0, -1)
        assert positions == [d] * m
        work_twice.append(before - sum(bank))
    field_end = flux.copy()
    bank_delta = [b - a for a, b in zip(at_delivery, bank)]
    for _ in range(laps * length):
        hop(0, 1)
    assert bank == at_delivery and positions == [d] * m
    for carrier in reversed(range(m)):
        for _ in range(d):
            hop(carrier, -1)
    assert flux == [0] * length and bank == capacity and positions == [0] * m
    return field_end, work_twice, bank_delta


def cut_minimum_twice(number, total):
    floor, above = divmod(total, number)
    return (number - above) * floor ** 2 + above * (floor + 1) ** 2


def run():
    length, d, m = 6, 2, 192
    laps = m * d // length
    flux, twice, bank_delta = route(m, d, length, laps, 1)
    opposite, mirror_twice, mirror_delta = route(m, d, length, laps, -1)
    assert opposite == [-n for n in flux] and mirror_twice == twice and mirror_delta == bank_delta
    assert flux == [128, 128, -64, -64, -64, -64]
    assert twice == [length * (2*k + 1) - 2*m*d for k in range(laps)]
    assert bank_delta == [20480, 20480, -4096, -4096, -4096, -4096]
    assert sum(twice) == -24576
    _, other, _ = route(m, d, length, laps, 1, unseen_gap=True)
    assert other[:-1] == twice[:-1] and (twice[-1], other[-1]) == (-6, 2)

    e0 = Fraction(d * m*m, 2)
    end_energy = Fraction(sum(n*n for n in flux), 2)
    cut_energy = Fraction(sum(cut_minimum_twice(length**2, n) for n in flux), 2)
    cut_continuous = Fraction(sum(n*n for n in flux), 2*length**2)
    assert end_energy == 24576 and e0 == 36864
    assert cut_energy == 704 and cut_continuous == Fraction(2048, 3)

    def one_dimensional_residual(charge, k):
        return Fraction((charge * d - length * k)**2, 2 * length)

    counter_flux, _, _ = route(191, d, length, 64, 1)
    assert min(one_dimensional_residual(191, k) for k in range(-200, 201)) == Fraction(1, 3)
    assert Fraction(sum(n*n for n in counter_flux), 2) - Fraction(191**2 * d*(length-d), 2*length) == Fraction(1, 3)
    cube_residual = Fraction((m*d - 63*length)**2, 2 * length**3)
    assert cube_residual == Fraction(1, 12)

    return {
        "model": {"period": length, "separation": d, "unit_pairs": m, "edge_energy": "E0*n^2/2"},
        "one_carrier_after_delivery": {
            "windings": laps, "serial_hops": laps*length, "delivery_hops": m*d,
            "field_final_for_positive_root": flux,
            "energy_at_delivery_and_final_in_E0": [int(e0), int(end_energy)],
            "bank_changes_in_E0": [x//2 for x in bank_delta],
            "first_second_and_last_lap_work_in_E0": [twice[i]//2 for i in (0, 1, -1)],
            "alternative_last_lap_work_in_E0": other[-1]//2,
            "last_reached_free_ring_excess_at_378_hops_in_E0": str(one_dimensional_residual(m, 63)),
            "191_pairs_best_excess_in_E0": str(one_dimensional_residual(191,64)),
            "full_inverse_both_source_signs": True
        },
        "full_cube_six_plane_test": {
            "oriented_plane_totals_at_zero_mean_x_flux": flux,
            "number_of_x_links_per_plane": length**2,
            "integer_lower_bound_x_energy_in_E0": int(cut_energy),
            "continuous_plane_bound_in_E0": str(cut_continuous),
            "harmonic_excess_floor_vs_free_Poisson_at_378_hops_in_E0": str(cube_residual)
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = (json.dumps(run(), indent=2, ensure_ascii=False) + "\n").encode()
    target = Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        if data != target.read_bytes():
            raise ValueError("winding receipts or finite material transport changed")
    else:
        target.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
