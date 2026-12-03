"""Generate two physical colour operations from fresh material samples and one exchange."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
EYE = np.eye(3, dtype=complex)


def mat_exp_herm(h, time):
    eig, basis = np.linalg.eigh(h)
    return (basis * np.exp(-1j * time * eig)) @ basis.conj().T


def nice(x):
    return 0.0 if abs(x) < 5e-10 else float(f'{x:.9g}')


def complex_pair(x):
    return [nice(x.real), nice(x.imag)]


def channel_matrix(sample, theta):
    # Columns are outputs on matrix units; row-major flattening throughout.
    c, s = math.cos(theta), math.sin(theta)
    result = np.zeros((9, 9), dtype=complex)
    for j in range(9):
        unit = np.zeros((3, 3), dtype=complex)
        unit.flat[j] = 1
        out = c*c*unit + s*s*sample*np.trace(unit) - 1j*c*s*(sample @ unit - unit @ sample)
        result[:, j] = out.reshape(-1)
    return result


def kraus(channel):
    # Choi indices (output row,input row; output col,input col).
    choi = channel.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9)
    values, vectors = np.linalg.eigh((choi + choi.conj().T) / 2)
    assert min(values) > -2e-10
    ops = [math.sqrt(x)*v.reshape(3,3) for x, v in zip(values, vectors.T) if x > 1e-13]
    assert np.linalg.norm(sum(op.conj().T @ op for op in ops) - EYE) < 2e-9
    return ops


def switch_trace(ops_u, ops_v):
    # A bank is used once in either order, with a shared physical dilation in the two arms.
    return sum(np.trace((v @ u).conj().T @ (u @ v)) for u in ops_u for v in ops_v) / 3


def reduced_after_first(angle, sample):
    # Independent full 3x3 physical SWAP check, before using the 9-dimensional shortcut.
    swap = np.eye(9).reshape(3,3,3,3).transpose(1,0,2,3).reshape(9,9)
    unitary = mat_exp_herm(swap, angle)
    actual = np.zeros((9,9), complex)
    for k in range(9):
        unit = np.zeros((3,3), complex)
        unit.flat[k] = 1
        evolved = unitary @ np.kron(unit, sample) @ unitary.conj().T
        actual[:,k] = np.trace(evolved.reshape(3,3,3,3),axis1=1,axis2=3).ravel()
    return actual


def block(sample, t, n):
    eps = t / n
    phi = np.linalg.matrix_power(channel_matrix(sample, eps), n)
    good = np.linalg.matrix_power(math.cos(eps)*EYE - 1j*math.sin(eps)*sample, n)
    return phi, good, mat_exp_herm(sample, t)


def isometry_deviation(good, ideal):
    k = ideal.conj().T @ good
    squared = np.linalg.eigvalsh(2*EYE-k-k.conj().T)[-1]
    return math.sqrt(max(0, squared))


def finite(sigma, pure, fraction, denominator):
    t_d, t_p, t_inverse = 4*math.pi, 2*math.pi/3, 4*math.pi/3
    bank_sizes = [round(t * denominator / math.pi) for t in (t_d, t_inverse, fraction*t_d, t_p)]
    du, gi, dv, gf = [block(state, t, n) for state,t,n in
                      zip([sigma,pure,sigma,pure],[t_d,t_inverse,fraction*t_d,t_p],bank_sizes)]
    vc = gf[0] @ dv[0] @ gi[0]
    vgood = gf[1] @ dv[1] @ gi[1]
    vunit = gf[2] @ dv[2] @ gi[2]
    measured = switch_trace(kraus(du[0]), kraus(vc))
    ideal = switch_trace([du[2]], [vunit])
    largest = max(isometry_deviation(vgood @ du[1], vunit @ du[2]),
                  isometry_deviation(du[1] @ vgood, du[2] @ vunit))
    theta = math.pi / denominator
    budget = sum(bank_sizes)*theta**2
    num_rays = bank_sizes[1] + bank_sizes[3]
    screened_stock = 4*num_rays
    expected_rays = screened_stock*3/11
    shortage_upper = math.exp(-(expected_rays-num_rays)**2/(2*expected_rays))
    assert largest < math.sqrt(budget) + 1e-8
    assert abs(measured-ideal) < 2*budget + 1e-8
    return {'slice_pi_over': denominator, 'sigma_samples': bank_sizes[0]+bank_sizes[2],
            'ray_samples': bank_sizes[1]+bank_sizes[3],
            'mean_marked_source_draws': nice(bank_sizes[0]+bank_sizes[2]+(bank_sizes[1]+bank_sizes[3])*11/3),
            'total_cap_with_four_draws_per_required_ray': sum((bank_sizes[0],bank_sizes[2],screened_stock)),
            'prelaunch_shortage_chernoff_upper': float(f'{shortage_upper:.9g}'),
            'raw_loop_overlap': complex_pair(measured), 'raw_X_plus': nice((1+measured.real)/2),
            'raw_Y_plus': nice((1+measured.imag)/2), 'reversed_Y_plus': nice((1-measured.imag)/2),
            'ideal_limit': complex_pair(ideal), 'observed_overlap_deviation': nice(abs(measured-ideal)),
            'worst_joint_ideal_return_isometry_distance_on_two_paths': nice(largest),
            'uniform_joint_isometry_upper': nice(math.sqrt(budget)),
            'diagonal_gate_half_diamond_error_lower_from_two_eigenstates': nice((1-math.cos(theta)**(2*bank_sizes[0]))/2),
            'uniform_raw_complex_overlap_error_upper': nice(min(2.,2*budget))}


def calculate():
    data = json.loads((HERE/'inputs.json').read_text(encoding='utf-8'))
    old = json.loads((HERE/data['existing_material']).read_text(encoding='utf-8'))
    assert 'conjugate' in old['initial_colour']
    lam = np.array(data['source_probabilities'])
    source = np.diag(np.sqrt(lam))
    flag = 1 / np.sqrt(lam)
    flag /= np.linalg.norm(flag)
    conditional = source @ flag
    probability = np.vdot(conditional, conditional).real
    pure = np.outer(conditional, conditional.conj()) / probability
    sigma = source @ source.conj().T
    assert np.allclose(pure, np.full((3,3),1/3))
    assert abs(probability - 3/11) < 1e-12
    for sample in (sigma,pure):
        assert np.allclose(reduced_after_first(0.31,sample), channel_matrix(sample,0.31))
    moments = [np.trace(sigma @ sigma), np.trace(sigma @ sigma @ sigma),np.trace(pure @ pure),
               np.trace(pure @ sigma),np.trace(pure @ sigma @ sigma)]
    weights = np.linalg.solve(np.stack([np.ones(3),lam,lam**2]), [1,moments[3].real,moments[4].real])
    assert np.allclose(weights,[1/3]*3)
    rows = {str(t): [finite(sigma, pure, t, n) for n in data['slice_denominators']]
            for t in data['held_out_diagonal_fractions_inside_conjugate']}
    # Invariant source without the coherently accessible neutral flag.
    classical_ray = np.diag(np.diag(pure))
    assert np.allclose(classical_ray,EYE/3)
    a = mat_exp_herm(sigma, 4*math.pi)
    g = mat_exp_herm(classical_ray,2*math.pi/3)
    assert np.allclose(g @ a @ g.conj().T,a)
    erased = {str(n): finite(sigma,classical_ray,1,n)['raw_loop_overlap'] for n in data['slice_denominators']}
    return {'invariant_calibrations': [nice(x.real) for x in moments],
            'ray_herald_probability': nice(probability), 'inferred_spectral_weights': [nice(x) for x in weights],
            'ordered_holds': rows, 'erased_tag_competitor_ideal_overlap': [1,0],
            'erased_tag_competitor_finite_overlaps': erased,
            'finite_source_freshness': 'each use has independent material and its own purification; same frames and banks used in the two orders'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = calculate()
    target = HERE/'results.json'
    if args.check:
        if json.loads(target.read_text(encoding='utf-8')) != result:
            raise SystemExit('round 1886 results differ')
    else:
        target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('1886', hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
