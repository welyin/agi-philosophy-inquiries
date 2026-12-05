"""Finite-window null ray cross ratios and independent smeared current integrals."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent


def step(q, length):
    if q == 0.0:
        return np.array([[1., length], [0., 1.]])
    scale = math.sqrt(abs(q))
    angle = scale * length
    if q > 0:
        diag, mix = math.cosh(angle), math.sinh(angle) / scale
    else:
        diag, mix = math.cos(angle), math.sin(angle) / scale
    return np.array([[diag, mix], [q * mix, diag]])


def transfer(edges, cells, left, right):
    matrix = np.eye(2)
    for a, b, q in zip(edges, edges[1:], cells):
        span = min(right, b) - max(left, a)
        if span > 0:
            matrix = step(q, span) @ matrix
    return matrix


def radar(edges, cells, at):
    matrix = transfer(edges, cells, edges[0], at)
    assert matrix[0, 0] > 0.
    return matrix[0, 1] / matrix[0, 0]


def sharp(edges, cells, first, second):
    a, b = first
    c, d = second
    def distance(x, y):
        return transfer(edges, cells, x, y)[0, 1]
    return math.log(distance(b, d)*distance(a, c)/(distance(a, d)*distance(b, c)))


def smooth_cross(edges, cells, first, second, half_width, order):
    nodes, weights = leggauss(order)
    total = 0.
    for x, wx in zip(nodes, weights):
        for y, wy in zip(nodes, weights):
            total += wx * wy * sharp(edges, cells, first+half_width*x, second+half_width*y)
    return total / 4.


def gate(x, window, width):
    left, right = window
    return max(0., min(width, x-left)-max(-width, x-right))/(2*width)


def quadrature(window, width, edges):
    left, right = window
    cuts = sorted(set([left-width, left+width, right-width, right+width]
                      + [t for t in edges if left-width < t < right+width]))
    nodes, weights = leggauss(14)
    result = []
    for lo, hi in zip(cuts, cuts[1:]):
        for z, weight in zip(nodes, weights):
            x = (lo+hi)/2 + z*(hi-lo)/2
            result.append((x, weight*(hi-lo)/2*gate(x, window, width)))
    return result


def direct_kernel_integral(edges, cells, first, second, width):
    gates1, gates2 = (quadrature(window, width, edges) for window in (first, second))
    return sum(wx*wy/transfer(edges, cells, x, y)[0, 1]**2
               for x, wx in gates1 for y, wy in gates2)


def solve():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    edges = np.array(cfg["edges"])
    cells = np.array(cfg["q"])
    first, second = (np.array(cfg[key]) for key in ("first_window", "second_window"))
    width = cfg["smoothing_half_width"]
    order = cfg["legendre_order"]
    envelope = cfg["q_envelope_error"]
    assert math.sqrt(max(0, -min(cells-envelope)))*(edges[-1]-edges[0]) < math.pi
    def observable(c):
        return smooth_cross(edges, c, first, second, width, order)
    measured = observable(cells)
    lower, upper = observable(cells+envelope), observable(cells-envelope)
    fine = direct_kernel_integral(edges, cells, first, second, width)
    assert abs(fine-measured) < 3e-7 and lower < measured < upper
    a, b, c, d = [radar(edges, cells, x) for x in [*first, *second]]
    ratio = math.log((d-b)*(c-a)/((d-a)*(c-b)))
    assert abs(ratio-sharp(edges, cells, first, second)) < 1e-12
    # Same independently measured cell means. Reverse the subcell order.
    split = sorted([*edges, *((edges[:-1]+edges[1:])/2)])
    offset = cfg["alternate_subbin_offset"]
    alternatives = []
    for sign in [-1., 1.]:
        subcells = np.array([z+sign*delta for z in cells for delta in [-offset, offset]])
        assert np.allclose(subcells.reshape(-1, 2).mean(axis=1), cells)
        alternatives.append(smooth_cross(split, subcells, first, second, width, 24))
    assert abs(alternatives[0]-alternatives[1]) > upper-lower
    # These two public preparations have pointwise mean q equal to the
    # original cells, not merely the same integrated energy.
    pooled = sum(alternatives)/2
    assert pooled > measured + 2e-4
    source = json.loads((HERE.parent/"../archive_2486_2525/2495/results.json").read_text(encoding="utf-8"))
    parity_predictions = {}
    pattern = np.tile([-offset, offset], len(cells))
    for setting, frequencies in source["all_starts"]["tables_in_00_01_10_11_order"].items():
        assert abs(sum(frequencies)-1) < 2e-9
        even = (frequencies[0]+frequencies[3])/sum(frequencies)
        # Even addresses choose the first subcell ordering, odd the second.
        mean_q = np.repeat(cells, 2) + (1-2*even)*pattern
        pooled_actual = even*alternatives[0] + (1-even)*alternatives[1]
        single = smooth_cross(split, mean_q, first, second, width, 24)
        assert pooled_actual > single
        parity_predictions[setting] = {"probability_even":round(even, 8),
                                       "all_starts":round(pooled_actual, 8),
                                       "from_mean_stress":round(single, 8)}
    # Equal constant positive flux and thermal current kernel on an arbitrarily
    # chosen separated pair within the plateau.
    q, dt = .81, 1.25
    D = step(q, dt)[0, 1]
    assert abs(1/D**2 - q/math.sinh(math.sqrt(q)*dt)**2) < 1e-13
    return {"scaled_cross_covariance_minus_4pi": round(measured, 8),
            "independent_double_integral": round(fine, 8),
            "envelope_interval": [round(lower, 8), round(upper, 8)],
            "same_cell_means_different_subcell_histories": [round(x, 8) for x in alternatives],
            "pooled_two_histories": round(pooled, 8),
            "pooled_excess_over_prediction_from_mean_stress": round(pooled-measured, 8),
            "inherited_two_record_servo": parity_predictions,
            "four_radar_readings": [round(x, 8) for x in (a, b, c, d)],
            "sharp_radar_log_cross_ratio": round(ratio, 8),
            "constant_flux_window_temperature_in_clock_units": round(math.sqrt(q)/math.pi, 8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    record = (json.dumps(solve(), indent=2) + "\n").encode()
    output = HERE/"results.json"
    if parser.parse_args().check:
        assert record == output.read_bytes()
        print("2552 main", hashlib.sha256(record).hexdigest()[:12])
    else:
        output.write_bytes(record)
