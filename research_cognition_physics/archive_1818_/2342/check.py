"""Pair-only recurrence and connected orbital contribution in the Sr clock."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rounded(value):
    return round(float(value), 9)


def oscillator_coefficient():
    coefficient = 1.
    total = 0.
    for level in range(1, 45):
        coefficient *= (level + 0.5) / (4 * level)
        total += coefficient / (2 * level)
    exact = 2/math.sqrt(3) - 1 + math.log(4/(2 + math.sqrt(3)))
    np.testing.assert_allclose(total, exact, atol=1e-14, rtol=0)
    return total


def spectrum(n, values, frequency, alpha):
    gg, plus, minus = values
    direct, exchange = (plus + minus)/2, (plus - minus)/2
    edges = list(itertools.combinations(range(n), 2))
    channels = []
    for i, j in edges:
        interaction = gg*np.eye(n)
        interaction[i,i] = interaction[j,j] = direct
        interaction[i,j] = interaction[j,i] = exchange
        channels.append(interaction)
    pair = sum(channels) - len(edges)*gg*np.eye(n)
    connected = np.zeros((n,n))
    for left, right in itertools.permutations(range(len(edges)), 2):
        if set(edges[left]).intersection(edges[right]):
            connected -= alpha/frequency*(channels[left]@channels[right] - gg**2*np.eye(n))
    sym = np.ones(n)/np.sqrt(n)
    other = np.eye(n)[0] - np.eye(n)[1]
    other /= np.sqrt(2)
    for matrix in (pair, connected):
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-10)
        sep = np.vdot(sym,matrix@sym)-np.vdot(other,matrix@other)
        np.testing.assert_allclose(matrix, (other@matrix@other)*np.eye(n)+sep*np.outer(sym,sym),atol=1e-10)
    return np.array([[v@matrix@v for v in (sym,other)] for matrix in (pair,connected)])


def calculate():
    data = json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    units = data['numerics']
    nu = data['trap_frequency_Hz']
    ell = math.sqrt(units['h_J_s']/(4*math.pi**2*units['Sr87_mass_u']*units['u_kg']*nu))
    lengths = data['scattering_length_a0']
    values = [nu*math.sqrt(2/math.pi)*units['a0_m']*lengths[k]/ell for k in ('gg','eg_plus','eg_minus')]
    alpha = oscillator_coefficient()
    pieces = {n:spectrum(n, values, nu, alpha) for n in range(2,6)}
    gaps = {n:np.diff(-v.sum(axis=0))[0] for n,v in pieces.items()}
    np.testing.assert_allclose(gaps[4], 8/3*gaps[3]-2*gaps[2])
    np.testing.assert_allclose(gaps[5], 5*gaps[3]-5*gaps[2])
    side = data['three_atom_loss_rates_table_units_1e_neg30_cm6_s']
    _, obs_p, obs_m = side['measured']
    _, err_p, err_m = side['reported_errors']
    _, calc_p, calc_m = side['paper_calculated']
    return {
        'round':2342, 'harmonic_length_nm':rounded(ell*1e9),
        'single_shared_particle_second_order_coefficient':rounded(alpha),
        'contact_inputs_over_h_Hz_gg_plus_minus':list(map(rounded,values)),
        'leading_pair_only_Hz_n2_plus_minus':list(map(rounded,pieces[2][0])),
        'leading_pair_only_Hz_n3_plus_minus':list(map(rounded,pieces[3][0])),
        'connected_second_order_triple_clock_corrections_Hz_plus_minus':list(map(rounded,pieces[3][1])),
        'connected_branch_splitting_residual_D3_minus_1_5_D2_Hz':rounded(gaps[3]-1.5*gaps[2]),
        'reported_loss_ratio_plus_minus':rounded(obs_p/obs_m),
        'conditional_ratio_range_if_measurements_within_each_quoted_error':
            [rounded((obs_p-err_p)/(obs_m+err_m)),rounded((obs_p+err_p)/(obs_m-err_m))],
        'authors_microscopic_rate_ratio_plus_minus':rounded(calc_p/calc_m),
        'measured_relative_to_calculated_branch_ratio':rounded(obs_p*calc_m/(obs_m*calc_p)),
        'digitized_or_individually_tabulated_three_atom_shift_Hz':None
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2, allow_nan=False)+'\n').encode('utf8')
    path = HERE/'results.json'
    if args.check:
        if data != path.read_bytes():
            raise SystemExit('2342 replay mismatch')
    else:
        with path.open('xb') as file:
            file.write(data)
    print('2342',hashlib.sha256(data).hexdigest()[:12])


if __name__ == '__main__':
    main()
