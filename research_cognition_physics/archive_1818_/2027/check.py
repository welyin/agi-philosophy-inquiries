"""Witness a signed two-source yield on the named tree before introducing the tested phase."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
I, X, Y, Z = (np.eye(2), np.array([[0, 1], [1, 0]]),
              np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))
PAULIS = (I, X, Y, Z)
HADAMARD = (X + Z) / np.sqrt(2)
EMBED = np.eye(3)[:, :2]


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0)


def tidy(value):
    if isinstance(value, dict):
        return {k: tidy(v) for k, v in value.items()}
    if isinstance(value, (np.ndarray, list, tuple)):
        return [tidy(v) for v in value]
    return round(float(value), 11) or 0.0


def apply_source(operators, state):
    return sum(k @ state @ k.conj().T for k in operators)


def twirled_source(operators, state):
    return sum(p @ apply_source(operators, p @ state @ p) @ p for p in PAULIS) / 4


def success_and_block(operators):
    def counted(axis, input_axis, sign):
        out = apply_source(operators, (I + sign*input_axis)/2)
        return np.trace(axis @ out).real

    h = (counted(I, Z, 1) + counted(I, Z, -1))/2
    block = np.array([[(counted(i, j, 1)-counted(i, j, -1))/2
                       for j in (X, Z)] for i in (X, Z)])
    return h, block


def oriented_bound(h, block):
    s1, s2 = np.linalg.svd(block, compute_uv=False)
    signed_small = np.sign(np.linalg.det(block))*s2
    return np.array([s1+signed_small-h, h-s1+signed_small])


def matter(cfg):
    source = runpy.run_path(str(HERE/cfg['tree_program']))
    for sign in (1, 0):
        leaves, _, _ = source['prepared_leaf_pairs'](sign)
        pair = source['block'](leaves, 1)
        weight = np.linalg.norm(pair)**2
        close(weight, 3/8)
        close(pair, np.eye(3)*pair[0, 0])
        for v in [np.array([1, 0]), np.array([0, 1]),
                  (np.array([1, 1])/np.sqrt(2)), (np.array([1, -1])/np.sqrt(2))]:
            prepared = pair @ (EMBED @ v)
            close(np.outer(prepared, prepared.conj()), weight/3 * EMBED @ np.outer(v, v) @ EMBED.T)
    return weight/3


def operators_from_weights(weights):
    return [np.sqrt(w)*HADAMARD @ p for p, w in zip(PAULIS, weights)]


def signed_yield(operators):
    direct = np.trace(Y @ apply_source(operators, Y)).real/2
    area = sum((k[0, 0]*k[1, 1].conj()-k[1, 0]*k[0, 1].conj()).real for k in operators)
    close(direct, area)
    return direct


def calculate():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    herald = matter(cfg)
    tickets = cfg['tickets']
    weights = np.array(tickets['I_X_Y_Z_success']) / tickets['total']
    src = operators_from_weights(weights)
    h, block = success_and_block(src)
    bound = oriented_bound(h, block)
    tau = signed_yield(src)
    crossed_x, crossed_z = block[1, 0], block[0, 1]
    two_questions = np.array([-h+abs(crossed_x-crossed_z), h-abs(crossed_x+crossed_z)])
    close(two_questions, bound)
    phase_plate = np.diag([1, 1j])
    close(phase_plate @ ((I-1j*X)/np.sqrt(2)) @ phase_plate, HADAMARD)
    opposite = [k @ X for k in src]
    for sign in (1, -1):
        close(apply_source(opposite, (I+sign*X)/2), apply_source(src, (I+sign*X)/2))
    close(signed_yield(opposite), -tau)
    close(twirled_source(src, Y), tau*Y)
    close(twirled_source(src, I), h*I)
    close(bound, [-44/64, -28/64])
    # The two extremal maps give identical entire outputs on every real preparation.
    for counts, expected in [([43, 3, 4, 0], bound[0]), ([39, 7, 0, 4], bound[1])]:
        candidate = operators_from_weights(np.array(counts)/64)
        for axis in (I, X, Z):
            close(apply_source(candidate, axis), apply_source(src, axis))
        close(signed_yield(candidate), expected)
    # A poorer calibration permits both handednesses on the same physical ticket apparatus.
    blind = []
    for counts in ([20, 12, 4, 12], [28, 4, 12, 4]):
        candidate = operators_from_weights(np.array(counts)/64)
        blind.append((success_and_block(candidate), signed_yield(candidate)))
    close(blind[0][0][1], blind[1][0][1])
    close(blind[0][0][0], blind[1][0][0])
    # Additional explicit real channels with t of opposite sign for this same T.
    candidate = operators_from_weights(np.array([16, 16, 0, 16])/64)
    close(success_and_block(candidate)[1], blind[0][0][1])
    assert signed_yield(candidate)*blind[1][1] < 0

    ring = json.loads((HERE/cfg['ring_inputs']).read_bytes())['finite_material']
    shift = np.roll(np.eye(3), 1, axis=0)
    link = np.exp(1j*np.pi*ring['loop_phase_magnitude_over_pi']/3)
    ham = ring['onsite_energy']*np.eye(3)+ring['equal_hopping_magnitude']*(link*shift+link.conj()*shift.T)
    vals, basis = np.linalg.eigh(ham)
    gamma = np.pi * cfg['phase_magnitude_over_pi']
    change_of_columns = np.array([[1, 0], [2*np.cos(gamma), -1]])
    close(signed_yield([k @ change_of_columns for k in src]), -tau)
    for sign in (1, -1):
        close(change_of_columns @ [1, np.exp(-1j*sign*gamma)], [1, np.exp(1j*sign*gamma)])
    inputs = [(I+np.cos(gamma)*X+sign*np.sin(gamma)*Y)/2 for sign in (1, -1)]
    def read(U, rho):
        amp = U @ EMBED
        return np.diag(amp @ rho @ amp.conj().T).real

    reports = []
    for f in cfg['ring_time_in_pi_over_sqrt3']:
        time = np.pi*f/np.sqrt(3)
        U = (basis*np.exp(-1j*time*vals)) @ basis.conj().T
        kappa = read(U, Y)
        cosine = np.cos(np.sqrt(3)*time)
        close(kappa[2], np.sqrt(3)*(4*cosine**2-2*cosine-2)/9)
        probs = np.array([herald*read(U, twirled_source(src, rho)) for rho in inputs])
        diff = probs[0]-probs[1]
        close(diff, herald*np.sin(gamma)*tau*kappa)
        close(probs.sum(axis=1), [h*herald]*2)
        gauge_flip = np.diag([1, -1, 1])
        changed = gauge_flip @ U @ gauge_flip
        close(abs(changed), abs(U))
        close(read(changed, Y), -kappa)
        interval = sorted(herald*np.sin(gamma)*kappa[2]*bound)
        reports.append({'time':time,'reader_Y':kappa,'raw_plus_minus_rows':probs,
                        'raw_difference':diff,'raw_address2_interval':interval})
    close(reports[1]['reader_Y'][2], -reports[0]['reader_Y'][2]/2)
    close(reports[2]['reader_Y'], [0]*3)
    errors = cfg['error_budget']
    e_h, e_T = errors['h_absolute'], errors['real_block_operator_norm']
    assert np.linalg.svd(block, compute_uv=False)[1] > e_T
    robust = bound + np.array([-1, 1]) * (e_h+2*e_T)
    kmin = (reports[0]['reader_Y'][2]-errors['reader_calibration_absolute'])/2
    lower = herald*np.sin(gamma)*(-robust[1])*kmin
    assert lower > .015
    return tidy({'tree_single_chosen_herald_per_ready_root':herald, 'joint_raw_acceptance':herald*h,
                 'mean_success':h,'real_block_XZ':block,'unobserved_signed_y_interval':bound,
                 'two_crossed_answers_X_to_Z_and_Z_to_X':[crossed_x,crossed_z],
                 'actual_signed_y_for_example':tau, 'same_weak_real_tests_opposite_y':
                 [signed_yield(candidate),blind[1][1]],'windows':reports,
                 'with_calibration_errors_y_interval':robust,
                 'half_time_address2_raw_difference_lower_fixed_ring_and_clock':lower})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = calculate()
    output = json.dumps(result, ensure_ascii=False, indent=2)+'\n'
    path = HERE/'results.json'
    if args.check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit('Stored results differ')
    else:
        path.write_text(output, encoding='utf8')
    print('2027', hashlib.sha256(output.encode()).hexdigest()[:12])
