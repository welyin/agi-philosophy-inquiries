"""Measure output colour swap and heat return on the two active carriers."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
D = 3
I = np.eye(D)


def swap(dimension):
    basis = np.eye(dimension * dimension)
    return basis.reshape((dimension,) * 4).swapaxes(0, 1).reshape(basis.shape)


def block(low, high):
    return np.block([[low, 0 * low], [0 * high, high]])


def trace_mean(a):
    return np.trace(a) / D


def active_table(u0, u1, v0, v1, phase=0, marker_overlap=1.0, reverse=False):
    """Keep the exit marker and both initial duals, trace them only at the end."""
    full_swap = swap(2 * D)
    split = (np.eye(36) - 1j * full_swap) / np.sqrt(2)
    low_high = [6 * a + 3 + b for a in range(D) for b in range(D)]
    high_low = [6 * (3 + a) + b for a in range(D) for b in range(D)]
    first, second = (high_low, low_high) if reverse else (low_high, high_low)
    source = np.eye(36)[:, first] / D
    hold = np.kron(block(u0, np.exp(1j * phase) * u1), block(v0, v1))
    midway = hold @ split @ source
    # The real marker records A's middle energy. Columns label the untouched duals.
    vectors = [[1, 0], [marker_overlap, np.sqrt(1 - abs(marker_overlap) ** 2)]]
    paths = []
    for marker_label in range(2):
        tagged = np.zeros_like(midway)
        tagged[low_high] = vectors[0][marker_label] * midway[low_high]
        tagged[high_low] = vectors[1][marker_label] * midway[high_low]
        paths.append(split.conj().T @ tagged)
    table = np.zeros((2, 2))
    for row, cells in enumerate([first, second]):
        for col, sign in enumerate([1, -1]):
            parity = (np.eye(9) + sign * swap(D)) / 2
            table[row, col] = sum(np.linalg.norm(parity @ out[cells]) ** 2 for out in paths)
    assert np.isclose(table.sum(), 1)
    return table


def signal(table):
    return D * (table[0, 0] - table[0, 1] - table[1, 0] + table[1, 1])


def complex_signal(u0, u1, v0, v1, **options):
    real = signal(active_table(u0, u1, v0, v1, **options))
    imag = -signal(active_table(u0, u1, v0, v1, np.pi / 2, **options))
    return complex(real, imag)


def serial(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return {k: serial(item) for k, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [serial(item) for item in value]
    if isinstance(value, (complex, np.complexfloating)):
        return serial([value.real, value.imag])
    number = float(value)
    return 0.0 if abs(number) < 1e-11 else float(f'{number:.11g}')


def run():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    old = json.loads((HERE/cfg['registered_exchange']).read_bytes())
    ready = next(r['either_nonzero_heat'] for r in old['material_trials']
                 if r['theta_over_pi'] == 0.25 and r['model'] == 'whole_carrier')
    fourier = np.exp(2j * np.pi * np.outer(np.arange(D), np.arange(D)) / D) / np.sqrt(D)
    rows = []
    for angle in cfg['registered_splitting_times_clock']:
        base = np.diag(np.exp(-1j * angle * np.array([-1, 0, 1])))
        for name, rotated in [('aligned', base), ('fourier', fourier @ base @ fourier.conj().T)]:
            table = active_table(base, rotated, I, I)
            inferred = complex_signal(base, rotated, I, I)
            expected = trace_mean(base.conj().T @ rotated)
            assert np.allclose(inferred, expected)
            for phase in [0, np.pi / 2]:
                assert np.allclose(active_table(base, rotated, I, I, phase),
                                   active_table(base, rotated, I, I, phase, reverse=True))
            rows.append({'angle': angle, 'model': name, 'rows_return_change_columns_plus_minus': table,
                         'joint_per_original': ready * table, 'relative_trace': inferred,
                         'squared_Frobenius_distance_from_phase': 2 * D * (1 - abs(inferred))})

    end = base
    shifted = np.exp(1j * np.pi / 2) * end
    diffuse = fourier @ end @ fourier.conj().T
    assert np.allclose(active_table(end, shifted, I, I), active_table(end, diffuse, I, I))
    shift_signal = complex_signal(end, shifted, I, I)
    assert np.isclose(shift_signal, 1j)
    for phase in [0, np.pi / 2]:
        assert np.allclose(active_table(end, end, I, I, phase, 0),
                           active_table(end, diffuse, I, I, phase))
    tagged = complex_signal(end, end, I, I, marker_overlap=0.3 + 0.4j)
    assert np.isclose(tagged, 0.3 + 0.4j)
    tv = np.abs(rows[-2]['rows_return_change_columns_plus_minus'] -
                rows[-1]['rows_return_change_columns_plus_minus']).sum() / 2
    assert np.isclose(tv, 1/6)
    weyl_x, weyl_z = np.roll(I, 1, axis=0), np.diag(np.exp(2j*np.pi*np.arange(D)/D))
    u0, v0, v1 = weyl_z, weyl_x, I
    u1 = v0.conj().T @ u0
    dual_read = trace_mean(u0.conj().T @ v0 @ v1.conj().T @ u1)
    output_read = complex_signal(u0, u1, v0, v1)
    assert np.isclose(dual_read, 1) and np.isclose(output_read, np.exp(2j*np.pi/3))
    return serial({'first_heat_receipt_per_original': ready, 'readings': rows,
                   'end_point_tv': tv, 'tv_per_original_if_fails_are_common': ready * tv,
                   'one_trial_equal_prior_optimum_post_energy_invariant': (1 + tv) / 2,
                   'pure_scalar_phase_quadratures': shift_signal, 'partial_marker_quadratures': tagged,
                   'noninert_B_control': {'active': output_read, 'dual': dual_read}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    result = run()
    body = json.dumps(result, indent=2) + '\n'
    path = HERE/'independent_results.json'
    if parser.parse_args().check:
        assert json.loads(path.read_bytes()) == result
    else:
        path.write_text(body, encoding='utf-8')
    print('1891 independent', hashlib.sha256(body.encode()).hexdigest()[:12])
