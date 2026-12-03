"""Two successive local exchange readouts on three labeled qutrits."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
LABELS = list(itertools.product(range(3), repeat=3))
INDEX = {label: index for index, label in enumerate(LABELS)}


def index_permutation(order):
    gate = np.zeros((27, 27))
    for col, label in enumerate(LABELS):
        new_label = tuple(label[k] for k in order)
        gate[INDEX[new_label], col] = 1
    return gate


def sign(order):
    inversions = sum(a > b for a, b in itertools.combinations(order, 2))
    return 1 if inversions % 2 == 0 else -1


def pair_reduction(rho, omitted):
    return np.trace(rho.reshape([3] * 6), axis1=omitted, axis2=omitted + 3).reshape(9, 9)


def prob(effect, rho):
    return float(np.trace(effect @ rho).real)


def dyad(ket):
    return np.outer(ket, ket.conj())


def as_number(value):
    return 0 if abs(value) < 1e-12 else float(f'{value:.12g}')


def rates(rho, first, both, antisym):
    p1 = prob(first, rho)
    joint = prob(both, rho)
    weight = prob(antisym, rho)
    assert abs(4 * joint - p1 - 3 * weight) < 1e-12
    return {'first_odd': as_number(p1), 'both_odd': as_number(joint),
            'second_odd_given_first_odd': as_number(joint / p1),
            'volume_weight': as_number(weight)}


def calculate():
    orders = list(itertools.permutations(range(3)))
    parity = {order: sign(order) for order in orders}
    ident = np.eye(27)
    first = (ident - index_permutation((1, 0, 2))) / 2
    second = (ident - index_permutation((0, 2, 1))) / 2
    both = first @ second @ first
    antisym = sum(parity[o] * index_permutation(o) for o in orders) / 6
    assert np.allclose(4 * both - first, 3 * antisym)
    assert np.linalg.matrix_rank(antisym, tol=1e-9) == 1
    spectrum, multiplicity = np.unique(np.round(np.linalg.eigvalsh(both), 9),
                                        return_counts=True)
    volume = np.zeros(27)
    for order in orders:
        volume[INDEX[order]] = parity[order] / math.sqrt(6)
    assert np.allclose(antisym, dyad(volume))

    # Physically distinct permutations on each auxiliary three-cycle.
    root = np.exp(2j * math.pi / 3)
    by_orbit_frequency = {}
    for orientation in (-1, 1):
        orbit_start = next(o for o in orders if parity[o] == orientation)
        for frequency in (0, 1, 2):
            v = np.zeros(27, complex)
            label = orbit_start
            for j in range(3):
                v[INDEX[label]] = root**(frequency * j) / math.sqrt(3)
                label = (label[1], label[2], label[0])
            by_orbit_frequency[orientation, frequency] = dyad(v)
    rho_a = sum(by_orbit_frequency[o, 0] for o in (-1, 1)) / 2
    rho_b = sum(by_orbit_frequency[o, f] for o in (-1, 1) for f in (1, 2)) / 4
    for omitted in range(3):
        assert np.allclose(pair_reduction(rho_a, omitted), pair_reduction(rho_b, omitted))
    assert np.allclose(np.diag(rho_a), np.diag(rho_b))

    # Ordered shadow at slots 1,2 and actual receiver at slot 3.
    ideal = dyad(volume)
    dephased = np.zeros((27, 27))
    for color in range(3):
        filtered = volume * np.array([label[2] == color for label in LABELS])
        dephased += dyad(filtered)
    phase_flip = dyad(volume * np.array([-1 if label[2] == 2 else 1 for label in LABELS]))
    twist = np.kron(np.eye(9), np.diag([1, root, root**2]))
    wrong_frame = twist @ ideal @ twist.conj().T
    reported_with_shared_wrong_frame = prob(twist @ antisym @ twist.conj().T, wrong_frame)
    assert abs(reported_with_shared_wrong_frame - 1) < 1e-12
    probes = {'ideal': ideal, 'dephased': dephased, 'single_phase_flip': phase_flip,
              'distinct_frame': wrong_frame}
    expected = [1, 1/2, 1/3, 1/4]
    for matrix, rate in zip(probes.values(), expected):
        assert np.allclose(first @ matrix @ first, matrix)
        assert abs(prob(second, matrix) - rate) < 1e-12

    return {'space_dimension': 27, 'antisymmetric_rank': int(np.linalg.matrix_rank(antisym)),
            'sandwich_eigenvalues_and_multiplicities': {
                str(as_number(x)): int(n) for x, n in zip(spectrum, multiplicity)},
            'same_all_two_site_marginals': {'frequency_zero_mixture': rates(rho_a, first, both, antisym),
                                            'nonzero_frequency_mixture': rates(rho_b, first, both, antisym)},
            'known_antisymmetric_shadows_and_certain_receiver': {
                k: rates(v, first, both, antisym) for k, v in probes.items()},
            'same_twist_in_device_and_reader_false_score': as_number(reported_with_shared_wrong_frame),
            'constituted_trial_count_at_95pct_two_sided_error_1_over_12':
                math.ceil(72 * math.log(40))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = calculate()
    target = HERE / 'independent_results.json'
    if args.check:
        if json.loads(target.read_text(encoding='utf-8')) != result:
            raise SystemExit('independent results differ')
    else:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('1881 independent', hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
