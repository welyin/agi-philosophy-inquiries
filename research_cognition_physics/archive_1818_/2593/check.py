"""Finite, reproducible two-species echo on a single integer-field corridor."""
import argparse
import hashlib
from itertools import combinations, product
import json
from math import factorial
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SCALE = 1 << 68
ORDER = 46
TICKS = 48
TARGET = (1, 0, 1, 1, 0)
H = {-1: 2, 0: 4, 1: 8}  # Four times the local hopping in units J.


def matrix4(bits, charged=False, contact=0):
    size = len(bits) + 1
    matrix = [[0] * size for _ in range(size)]
    energy4 = 0
    for j, bit in enumerate(bits):
        link = (H[bit] + H[bit - 1]) // 2 if charged else H[bit]
        matrix[j][j + 1] = matrix[j + 1][j] = link
        if charged:
            energy4 += 2 * (1 - 2 * bit)  # sigma = J/2
            extra = contact if j + 1 < len(bits) and bit * bits[j + 1] else 0
            matrix[j + 1][j + 1] = energy4 + 4 * extra
    return matrix


def multiply(left, right):
    cols = list(zip(*right))
    return [[sum(a * b for a, b in zip(row, col)) for col in cols] for row in left]


def step_matrix(matrix):
    size = len(matrix)
    denom = 8 ** ORDER * factorial(ORDER)
    power = [[int(i == j) for j in range(size)] for i in range(size)]
    real = [[0] * size for _ in range(size)]
    imag = [[0] * size for _ in range(size)]
    for order in range(ORDER + 1):
        weight = denom // (8 ** order * factorial(order))
        target = real if order % 2 == 0 else imag
        sign = (1, -1, -1, 1)[order % 4]
        for i in range(size):
            for j in range(size):
                target[i][j] += sign * weight * power[i][j]
        if order < ORDER:
            power = multiply(matrix, power)
    return [[(real[i][j] * SCALE // denom, imag[i][j] * SCALE // denom)
             for j in range(size)] for i in range(size)]


def step(unitary, vector):
    result = []
    for row in unitary:
        re = sum(a * c - b * d for (a, b), (c, d) in zip(row, vector))
        im = sum(a * d + b * c for (a, b), (c, d) in zip(row, vector))
        result.append((re // SCALE, im // SCALE))
    return result


def sample(unitary, start, read, monitor):
    size = len(unitary)
    vec = [(int(j == start) * SCALE, 0) for j in range(size)]
    numerators = []
    for _ in range(TICKS):
        vec = step(unitary, vec)
        real, imag = vec[read]
        numerators.append(real * real + imag * imag)
        if monitor:
            vec[read] = (0, 0)
    return numerators


def echo(bits, contact=0):
    matrix = matrix4(bits, charged=True, contact=contact)
    unitary = step_matrix(matrix)
    last = len(bits)
    out = sample(unitary, 0, last, True)
    back = sample(unitary, last, 0, True)
    bins = [sum(out[i - 1] * back[k - i - 1] for i in range(1, k))
            for k in range(1, TICKS + 1)]
    return matrix, bins


def rounded(x):
    return round(x, 10)


def run():
    configurations = list(product((0, 1), repeat=len(TARGET)))
    traces = {b: sample(step_matrix(matrix4(b)), 0, 0, False) for b in configurations}
    distance = lambda a, b: max(abs(x - y) for x, y in zip(traces[a], traces[b]))
    minimum = min(distance(a, b) for a, b in combinations(configurations, 2))
    target_margin = min(distance(TARGET, b) for b in configurations if b != TARGET)
    mat, bins = echo(TARGET)
    altmat, alt = echo(TARGET, contact=3)
    subset = (12, 20, 32, 48)
    cumulative = lambda data: {str(k): rounded(sum(data[:k]) / SCALE**4) for k in subset}
    diff = [sum(bins[:k]) - sum(alt[:k]) for k in range(1, TICKS + 1)]
    biggest = max(range(TICKS), key=lambda k: abs(diff[k]))
    maxnorm4 = max(sum(abs(x) for x in row) for m in (mat, altmat) for row in m)
    assert maxnorm4 <= 40 and 5**(ORDER+1) * 10**26 < factorial(ORDER+1)
    assert minimum > SCALE**2 // 100000
    assert abs(diff[biggest]) > SCALE**4 // 100
    return {
        "all_trial_clock_ticks": TICKS, "time_per_tick_hbar_over_J": 0.5,
        "old_flux_target":list(TARGET), "candidate_old_flux_arrays":len(configurations),
        "neutral_trace_min_linf_probability_gap_any_two":rounded(minimum / SCALE**2),
        "neutral_trace_min_linf_probability_gap_target":rounded(target_margin / SCALE**2),
        "neutral_home_probability_selected_ticks":{str(k):rounded(traces[TARGET][k-1] / SCALE**2) for k in subset},
        "charged_reference_4H_over_J":mat, "charged_competitor_4H_over_J":altmat,
        "charged_visited_far_and_returned_by_tick":cumulative(bins),
        "competitor_visited_far_and_returned_by_tick":cumulative(alt),
        "largest_cumulative_contrast":{"tick":biggest+1,"base_minus_alternative":rounded(diff[biggest]/SCALE**4)},
        "old_background_field_energy_over_J":sum(TARGET) / 2,
        "field_energy_change_at_far_endpoint_over_J":sum(1-2*b for b in TARGET) / 2,
        "max_abs_row_sum_of_4H_registered_pair":maxnorm4,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path = HERE / "results.json"
    body = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise SystemExit("2593 reference data changed")
        subprocess.run([sys.executable, "-B", str(HERE / "mixed_background.py"), "--check"],
                       check=True, stdout=subprocess.DEVNULL)
    else:
        path.write_text(body, encoding="utf-8")
    print("2593 primary", hashlib.sha256(body.encode()).hexdigest()[:12])
