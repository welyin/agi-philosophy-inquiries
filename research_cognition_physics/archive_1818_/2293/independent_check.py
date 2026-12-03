"""Two opposite deformations and a joint measurement on two actual energy coins."""
import argparse
import hashlib
import json
from itertools import permutations
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE / 'independent_results.json'
PI = np.pi


def norm_test(value, tolerance=3e-12):
    assert np.linalg.norm(value) < tolerance


def value(x):
    return round(float(np.real(x)), 10) + 0.0


def permutation_matrix(order):
    return np.eye(27).reshape(3, 3, 3, 27).transpose((*order, 3)).reshape(27, 27)


def matrix_units(i, j, dimension):
    return np.outer(np.eye(dimension)[i], np.eye(dimension)[j])


def sectors(bonds):
    sym = np.zeros((27, 27))
    anti = sym.copy()
    for order in permutations(range(3)):
        inversions = sum(a > b for i, a in enumerate(order) for b in order[i+1:])
        op = permutation_matrix(order)
        sym += op / 6
        anti += (-1)**inversions * op / 6
    mixed = np.eye(27) - sym - anti
    swaps = []
    for i, j in bonds:
        order = list(range(3))
        order[i], order[j] = order[j], order[i]
        swaps.append(permutation_matrix(order))
    z = mixed @ swaps[0] @ mixed
    x = mixed @ (swaps[1] - swaps[2]) @ mixed / np.sqrt(3)
    y = (z @ x - x @ z) / (2j)
    for op in (x, y, z):
        norm_test(op @ op - mixed)
    norm_test(z @ x + x @ z)
    return mixed, swaps, z, x, y


def exchange(mixed, axis, coupling, gap, r):
    upper, lower = (mixed + axis)/2, (mixed - axis)/2
    raise_matter = upper @ coupling @ lower / (np.sqrt(3)/2)
    norm_test(raise_matter @ raise_matter.T.conj() - upper)
    k = np.kron(raise_matter, matrix_units(0, 1, 2))
    k += k.T.copy()
    unitary = np.eye(54) - 1j*k - k@k
    total = np.kron(r*axis, np.eye(2)) + np.kron(np.eye(27), gap*matrix_units(1, 1, 2))
    norm_test(total @ unitary - unitary @ total)
    norm_test(unitary.T.conj() @ unitary - np.eye(54))
    return unitary, upper, lower


def push(u, rho):
    return u @ rho @ u.T.conj()


def read_anti(left, right):
    joint = np.kron(left, right)
    one, two = np.eye(4)[1:3]
    antisym = (one-two)/np.sqrt(2)
    p = (antisym @ joint @ antisym).real
    phase = np.diag([1, 1, 1j, 1j])
    bs = np.eye(4, dtype=complex)
    bs[1:3, 1:3] = np.array([[1, -1j], [-1j, 1]])/np.sqrt(2)
    norm_test(push(bs @ phase, np.outer(antisym, antisym)) - np.outer(two, two))
    norm_test(push(bs @ phase, joint)[2, 2] - p)
    return p


def lab_solution(mixed, z, x, y, action, direction, fraction):
    lam = np.hypot(action, PI)
    frame = np.cos(PI*fraction)*mixed - 1j*direction*np.sin(PI*fraction)*y
    rotating = np.cos(lam*fraction)*mixed - 1j*np.sin(lam*fraction)*(action*z-direction*PI*y)/lam
    return frame @ rotating


def numeric_half(mixed, z, x, action, direction, steps):
    dt = 0.5/steps
    out = mixed.astype(complex)
    for i in range(steps):
        angle = 2*PI*direction*(i+0.5)*dt
        axis = np.cos(angle)*z + np.sin(angle)*x
        out = (np.cos(action*dt)*mixed - 1j*np.sin(action*dt)*axis) @ out
    return out


def calculate():
    cfg = json.loads((HERE/'inputs.json').read_text(encoding='utf-8'))
    mixed, swaps, z, x, y = sectors(cfg['bonds'])
    total = cfg['total_exchange']
    r = np.sqrt(3)*total/4
    gap = 2*r
    for angle in (0, .371, 1.29, PI):
        couplings = [total/3 + 2*r*np.cos(angle-2*PI*i/3)/3 for i in range(3)]
        h = sum(a*b for a, b in zip(couplings, swaps))
        norm_test(mixed @ h @ mixed - r*(np.cos(angle)*z + np.sin(angle)*x))
    p = 1/(1+np.exp(np.sqrt(3)))
    eta = 1-2*p
    word = matrix_units(5, 5, 27)
    prep, upper, lower = exchange(mixed, z, swaps[1], gap, r)
    select = np.trace(mixed @ word).real
    norm_test(select-2/3)
    incoherent = (upper @ word @ upper + lower @ word @ lower)/select
    prepared = push(prep, np.kron(incoherent, np.diag([1-p, p])))
    matter = np.trace(prepared.reshape(27, 2, 27, 2), axis1=1, axis2=3)
    norm_test(np.trace(matter @ upper)-p)
    collect, endpoint_plus, endpoint_minus = exchange(mixed, -z, swaps[1], gap, r)
    ground = matrix_units(0, 0, 2)
    results = {}
    for name, action in [('published_contract', PI*np.sqrt(3)), ('changed_duration', 2*PI*np.sqrt(2))]:
        lam = np.hypot(action, PI)
        flip = (PI*np.sin(lam/2)/lam)**2
        prob_high = p+eta*flip
        coins = []
        for direction in (1, -1):
            u = lab_solution(mixed, z, x, y, action, direction, 0.5)
            norm_test(numeric_half(mixed, z, x, action, direction, 1024)-u, 1.2e-5)
            after = push(u, matter)
            norm_test(np.trace(after @ endpoint_plus)-prob_high)
            joint = push(collect, np.kron(after, ground)).reshape(27, 2, 27, 2)
            coin = np.trace(joint, axis1=0, axis2=2)
            leftover = np.trace(joint, axis1=1, axis2=3)
            norm_test(np.trace(endpoint_minus @ leftover)-1)
            norm_test(coin[1, 1]-prob_high)
            coins.append(coin)
        same, opposite = read_anti(coins[0], coins[0]), read_anti(*coins)
        archive = np.diag(np.diag(coins[0]))
        erased = read_anti(archive, archive)
        norm_test(same-p*(1-p))
        norm_test(opposite-same-2*eta**2*flip*(1-flip))
        norm_test(erased-prob_high*(1-prob_high))
        norm_test(coins[0][0, 1]+coins[1][0, 1])
        results[name] = dict(duration_hbar_per_r=value(action), wrong_band=value(flip),
                             coin_up=value(prob_high), branch_rotation_work_per_gap=value(eta*flip),
                             collected_energy_per_gap=value(prob_high), antisym_same=value(same),
                             antisym_opposite=value(opposite), contrast=value(opposite-same),
                             antisym_energy_archived=value(erased))
    contrast = results['changed_duration']['contrast']
    source = 81/16384
    # With independent preparations, the two independent pre-heralds multiply.
    return dict(round=2293, mixed_sector_rank=int(round(np.trace(mixed))),
                ordered_word_source_per_root=value(source), mixed_acceptance=value(select),
                thermal_coin_excited=value(p), pair_qualification=value((source*select*(1-p))**2),
                beta_times_gap=value(np.sqrt(3)), gap_in_J0=value(gap), comparisons=results,
                relative_phase_pi_over_6_contrast_lower=value(contrast*np.cos(PI/6)),
                trials_per_group_for_one_sided_1pct_threshold=int(np.ceil(4*np.log(100)/contrast**2)),
                cyclic_geometric_phase_over_pi=[0.5, -0.5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = calculate()
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+'\n'
    if args.check:
        if OUT.read_bytes() != payload.encode():
            raise SystemExit('independent result mismatch')
    else:
        OUT.write_bytes(payload.encode())
    print('2293 independent', hashlib.sha256(payload.encode()).hexdigest()[:12])


if __name__ == '__main__':
    main()

