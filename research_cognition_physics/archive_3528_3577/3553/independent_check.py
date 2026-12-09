"""Vacuum-equivalent pair and oscillator ports, with two resolved source writes."""
from itertools import combinations_with_replacement
import json
import math
from pathlib import Path
import sys

import numpy as np


def write_matrix(port, physical_pairs):
    """One input quantum to two, in the orthonormal occupation basis."""
    count = len(port)
    rows = list(combinations_with_replacement(range(count), 2))
    matrix = np.zeros((len(rows), count))
    for row, (i, j) in enumerate(rows):
        if i == j:
            matrix[row, i] = port[i] * (2 if physical_pairs else math.sqrt(2))
        else:
            matrix[row, i] = port[j]
            matrix[row, j] = port[i]
    return matrix


def source_flip(matrix, seed, area):
    eigen, modes = np.linalg.eigh(matrix.T @ matrix)
    return float(np.abs(modes.T @ seed)**2 @ np.sin(area*np.sqrt(eigen))**2)


def compare(value, target):
    if isinstance(value, dict):
        assert value.keys() == target.keys()
        for key in value:
            compare(value[key], target[key])
    elif isinstance(value, list):
        assert len(value) == len(target)
        for left, right in zip(value, target):
            compare(left, right)
    else:
        assert math.isclose(float(value), float(target), rel_tol=2e-10, abs_tol=3e-12)


def compute():
    area = .35
    shell = np.array([1., -1.]) / math.sqrt(2)
    shell_values = {}
    for name, paired in [('linear', False), ('two_photons', True)]:
        matrix = write_matrix(shell, paired)
        strength = float(np.linalg.norm(matrix @ shell)**2)
        conditional = source_flip(matrix, shell, area)
        assert np.isclose(conditional, math.sin(area * math.sqrt(strength))**2)
        shell_values[name] = dict(fourth_moment=1+strength,
                                  fourth_cumulant=strength-2,
                                  second_write_conditional=conditional,
                                  both_tags=math.sin(area)**2 * conditional)

    # Independent finite representation of the B=0 difference-energy construction.
    # Split each mass bin into two disjoint, equal-strength microscopic channels.
    k, bins = .35, 4
    ds = 1/bins
    s = np.repeat((np.arange(bins)+.5)*ds, 2)
    h = s * math.sqrt(ds/2)
    static = np.diag(s+k*k) - np.outer(h, h) / (sum(s)*ds/2)
    eigen, modes = np.linalg.eigh(static)
    frequencies = np.sqrt(eigen)
    pole = modes[:, 0]
    np.testing.assert_allclose(pole**2, np.full(len(s), 1/len(s)), atol=1e-13)
    assert abs(frequencies[0]-k) < 2e-14
    # A physical coordinate port h·phi acting on the harmonic vacuum.
    raw_port = modes @ ((modes.T @ h) / np.sqrt(2*frequencies))
    port = raw_port / np.linalg.norm(raw_port)
    spectral = (modes.T @ port)**2
    assert np.isclose(sum(spectral), 1.)
    gap = frequencies[1] - k
    duration = 100/gap
    leakage = spectral[1:] @ np.sinc((frequencies[1:]-k)*duration/(2*np.pi))**2
    conditional_bound = (1-spectral[0])*4/(gap*duration)**2 / spectral[0]
    assert leakage / (spectral[0]+leakage) < conditional_bound

    channels = {}
    for name, paired in [('linear', False), ('two_photons', True)]:
        mat = write_matrix(port, paired)
        two_vac = float(np.linalg.norm(mat @ port)**2)
        two_pole = float(np.linalg.norm(mat @ pole)**2)
        compare(two_vac, 2+2*paired*sum(port**4))
        compare(two_pole, 1+spectral[0]+2*paired*sum(port**2*pole**2))
        channels[name] = dict(vacuum_fourth_moment=1+two_vac,
                              second_write_from_pole=two_pole)
    compare(channels['two_photons']['second_write_from_pole'] -
            channels['linear']['second_write_from_pole'], .25)

    # Degenerate eigenspaces have basis-dependent individual weights. Group equal lines.
    lines = []
    for w, weight in zip(frequencies, spectral):
        if lines and abs(w-lines[-1][0]) < 1e-10:
            lines[-1][1] += float(weight)
        else:
            lines.append([float(w), float(weight)])

    return dict(single_shell=dict(area=area, first_tag=math.sin(area)**2, **shell_values),
                critical_box=dict(k=k, bin_centres=list(s[::2]), polarizations_per_bin=2,
                                  lines_frequency_normalized_vacuum_weight=lines,
                                  raw_vacuum_strength=float(raw_port @ raw_port),
                                  finite_spectral_gap=gap, first_filter_duration=duration,
                                  conditional_filter_error_bound=conditional_bound,
                                  actual_conditional_out_of_line=float(leakage/(spectral[0]+leakage)),
                                  same_frequency_ports=channels))


if __name__ == '__main__':
    path = Path(__file__).with_name('independent_results.json')
    result = compute()
    if sys.argv[1:] == ['--check']:
        compare(result, json.loads(path.read_text(encoding='utf-8')))
        print('3553 independent OK')
    elif not sys.argv[1:]:
        path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    else:
        raise SystemExit('use --check or no argument')
