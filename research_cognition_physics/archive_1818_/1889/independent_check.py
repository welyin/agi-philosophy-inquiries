"""Post-receipt singlet comparison, physical rerouting and two-successor tradeoff."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DIM = 3
ID = np.eye(DIM, dtype=complex)
OMEGA = ID.ravel() / math.sqrt(DIM)


def dyad(ket):
    return np.outer(ket, ket.conj())


def rounded(value):
    return 0.0 if abs(value) < 1e-12 else float(f'{value:.12g}')


def marginal(state, dimensions, kept):
    traced = [i for i in range(len(dimensions)) if i not in kept]
    size = math.prod(dimensions[i] for i in kept)
    array = state.reshape(dimensions).transpose(kept + traced).reshape(size, -1)
    return array @ array.conj().T


def check():
    old = json.loads((HERE.parent/'1888'/'independent_results.json').read_bytes())
    old_row = next(r for r in old['material_trials']
                   if r['model'] == 'whole_carrier' and r['theta_over_pi'] == 0.25)
    old_p = 5/9
    assert math.isclose(old_p, old_row['old_pair_herald_all_inputs'])
    # Slot order A, T, T', A'. Both original and added pairs are globally neutral.
    pair = dyad(OMEGA)
    t_swap = np.eye(9).reshape(3,3,3,3).transpose(1,0,2,3).reshape(9,9)
    swap3 = np.kron(ID,t_swap)
    p1 = np.kron(pair, ID)
    p2 = swap3 @ p1 @ swap3
    assert np.allclose(p1 @ p2 @ p1, p1 / 9)
    assert np.allclose(p2 @ p1 @ p2, p2 / 9)
    top = max(np.linalg.eigvalsh(p1+p2))
    assert math.isclose(top, 4/3)
    swap4 = np.kron(swap3,ID)
    initial = np.kron(OMEGA,OMEGA)
    remapped = swap4 @ initial
    partial = (initial - 1j*remapped) / math.sqrt(2)
    filtered = (initial + remapped)/2
    keep = float(np.vdot(filtered,filtered).real)
    assert math.isclose(keep, 2/3)

    # All eight orthogonal matched-frame relative operations, including complex ones.
    x = np.roll(ID, 1, axis=0)
    z = np.diag(np.exp(2j*np.pi*np.arange(3)/3))
    errors = [np.kron(np.linalg.matrix_power(x,i) @ np.linalg.matrix_power(z,j), ID)
              for i,j in itertools.product(range(3), repeat=2) if i or j]
    effects = [u.conj().T @ pair @ u for u in errors]
    assert np.allclose(sum(effects),np.eye(9)-pair)
    rows = {}
    for name, state, share_flag, expected in [
        ('unchanged',initial,1,[1,1/9]),('T_Tprime_exchanged',remapped,1,[1/9,1]),
        ('coherent_half_exchange',partial,1,[5/9,5/9]),
        ('two_site_symmetric_postselection',filtered/math.sqrt(keep),keep,[2/3,2/3])]:
        rates = []
        for port in (1,2):
            rho = marginal(state,[3]*4,[0,port])
            f = np.trace(pair@rho).real
            wrong = np.array([np.trace(effect@rho).real for effect in effects])
            assert abs(wrong.mean()-(1-f)/8) < 1e-12
            assert abs(f-expected[port-1]) < 1e-12
            assert np.allclose(wrong,wrong.mean())
            rates.append({'common_transports':rounded(f),'orthogonal_relative_transport_mean':rounded(wrong.mean()),
                          'contrast':rounded(f-wrong.mean()),'equal_correct_full_old_denominator':rounded(old_p*share_flag*f)})
        for port in range(4):
            assert np.allclose(marginal(state,[3]*4,[port]),ID/3)
        rows[name] = {'second_herald_given_old_success':rounded(share_flag),
                      'old_and_new_herald_per_ready_trial':rounded(old_p*share_flag),
                      'AT_and_ATprime':rates}

    # Two distinguishable physical instruments with identical prior records on arbitrary unknowns.
    psi_br = np.array([1,0,2j,0,-1j,3],dtype=complex)
    psi_br /= np.linalg.norm(psi_br)
    invariant = [marginal(np.kron(st,psi_br),[3,3,3,3,3,2],[4,5]) for st in [initial,remapped]]
    assert np.allclose(invariant[0],dyad(psi_br)) and np.allclose(invariant[1],invariant[0])
    c = 1/3
    f1 = .99
    hi = (c*math.sqrt(f1) + math.sqrt((1-c*c)*(1-f1)))**2
    return {'old_half_exchange_success':rounded(old_p),'comparison_representation_dimension':DIM,
            'two_singlet_projector_sum_norm':rounded(top),'conditional_sharing_examples':rows,
            'max_second_reference_if_first_at_least_0.99':rounded(hi),
            'max_second_contrast_if_first_at_least_0.99':rounded((9*hi-1)/8),
            'both_comparisons_with_disjoint_fresh_batches':True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    data = check()
    output = HERE/'independent_results.json'
    if args.check:
        if json.loads(output.read_text(encoding='utf-8')) != data:
            raise SystemExit('independent results differ')
    else:
        output.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('1889 independent',hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:12])
