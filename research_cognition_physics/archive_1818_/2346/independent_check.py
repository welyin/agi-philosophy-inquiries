"""Audit clock-edge closure using the authors' Fig4.csv, in cm."""
import argparse
import ast
import csv
import hashlib
import itertools
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load_edges():
    data = (HERE / 'Fig4.csv').read_bytes()
    assert hashlib.md5(data).hexdigest() == '53987b91b94d75d844f865ac0a778e75'
    header, units, raw = list(csv.reader(data.decode().splitlines()))
    assert set(units) == {'cm'}
    pairs = [ast.literal_eval(item) for item in header[::2]]
    values = dict(zip(pairs, (F(item) for item in raw[::2])))
    sigmas = dict(zip(pairs, (F(item) for item in raw[1::2])))
    return pairs, values, sigmas


def walk(path, weights):
    return sum(weights[min(a, b), max(a, b)] * (1 if b > a else -1)
               for a, b in zip(path, path[1:]))


def calculate():
    pairs, y, sigma = load_edges()
    cycles = []
    for length in range(3, 6):
        for vertices in itertools.combinations(range(1, 6), length):
            for middle in itertools.permutations(vertices[1:]):
                if middle[0] > middle[-1]:
                    continue
                path = (vertices[0], *middle, vertices[0])
                err = walk(path, y)
                scale = sum(sigma[min(a, b), max(a, b)] for a, b in zip(path, path[1:]))
                cycles.append((path, err, abs(err) / length, abs(err) / scale))
    extreme = max(cycles, key=lambda r: r[2])
    weighted = max(cycles, key=lambda r: r[3])
    radius = extreme[2]
    # Differences bounded by y + radius give upper directed weights; shortest
    # paths from vertex 1 construct one compatible set of five potentials.
    distances = {1: F(0)}
    for _ in range(4):
        for (a, b), val in y.items():
            for i, j, upper in ((a, b, val + radius), (b, a, -val + radius)):
                if i in distances:
                    candidate = distances[i] + upper
                    distances[j] = min(candidate, distances.get(j, candidate))
    max_error = max(abs(y[a, b] - distances[b] + distances[a]) for a, b in pairs)
    assert max_error == radius
    mismatches = {(a, b): y[a, b] - walk(list(range(a, b + 1)), y)
                  for a, b in pairs if b > a + 1}

    # Can all ten *quoted individual variances* be endpoint differences?
    spread = np.zeros((5, 5))
    incidence = np.zeros((len(pairs), 5))
    for n, (a, b) in enumerate(pairs):
        spread[a-1,b-1] = spread[b-1,a-1] = float(sigma[a,b]) ** 2
        incidence[n,a-1], incidence[n,b-1] = -1, 1
    center = np.eye(5) - np.ones((5, 5)) / 5
    gram = -center @ spread @ center / 2
    spectrum = np.linalg.eigvalsh(gram)
    assert min(spectrum) > -1e-12 and min(spectrum[1:]) > 0
    node_covariance = incidence @ gram @ incidence.T
    marginal = np.diag(node_covariance)
    assert np.allclose(marginal, [float(sigma[p]) ** 2 for p in pairs])
    loop = np.array([int(p == (3,4)) + int(p == (4,5)) - int(p == (3,5)) for p in pairs])
    assert np.allclose(loop @ node_covariance, 0)
    sigma_independent = np.sqrt(loop @ np.diag(marginal) @ loop)
    # Independently transcribed supplementary Table 1 (author version, p.53).
    # Same underlying observations at finer printed precision, not a new sample.
    source_shifts = dict(zip(pairs, map(F, ['-2.71','-4.68','-2.04','-2.52',
                         '-7.23','-5.78','-6.22','-7.91','-8.90','-11.96'])))
    cm_per_unit = F(299792458 ** 2 * 100, 10 ** 19) / F('9.803')
    assert all(abs(y[p] + cm_per_unit * source_shifts[p]) <= F('0.005')
               + cm_per_unit * F('0.005') for p in pairs)
    four_edge_shift = walk(extreme[0], source_shifts)
    refined_lower = (abs(four_edge_shift) / 4 - F('0.005')) * cm_per_unit
    return {
        'published_fig4_md5': '53987b91b94d75d844f865ac0a778e75',
        'path_holdouts_long_edge_minus_sum_of_adjacent_cm':
            {str(p): float(v) for p,v in mismatches.items()},
        'undirected_simple_cycles_tested': len(cycles),
        'max_mean_cycle_path': extreme[0], 'cycle_sum_cm': str(extreme[1]),
        'minimax_additive_residual_cm': str(radius),
        'minimax_lower_allowing_half_last_decimal_cm': str(radius - F(1,200)),
        'one_compatible_node_coordinate_cm': {str(v): str(distances[v]) for v in range(1,6)},
        'minimax_in_units_of_each_printed_sigma': str(weighted[3]),
        'weighted_extreme_cycle': weighted[0],
        'endpoint_gram_eigenvalues_cm2': np.round(spectrum.clip(0), 10).tolist(),
        'loop345_diagonal_covariance_sd_cm': round(float(sigma_independent),10),
        'loop345_node_covariance_sd_cm': 0,
        'loop345_sd_interval_from_marginals_only_cm': [0, float(sigma[3,4]+sigma[4,5]+sigma[3,5])],
        'author_supplement_cycle_frequency_sum_1e_19': float(four_edge_shift),
        'height_cycle_cm_from_same_supplement': round(float(-cm_per_unit*four_edge_shift),10),
        'minimax_lower_cm_from_rounded_frequency_cells': round(float(refined_lower),10)
    }


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    raw = (json.dumps(calculate(), indent=2) + '\n').encode()
    target = HERE / 'independent_results.json'
    if ap.parse_args().check:
        assert raw == target.read_bytes()
    else:
        with target.open('xb') as out:
            out.write(raw)
    print('2346 independent', hashlib.sha256(raw).hexdigest()[:12])
