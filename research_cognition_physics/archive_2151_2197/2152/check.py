"""Mirror total-momentum ports of one normal-ordered heavy-to-light-pair contact."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def roundnum(x):
    return round(float(x), 9)


def energy(mass, index, step):
    return math.sqrt(mass**2 + sum((n*k)**2 for n, k in zip(index, step)))


def build(sign, light, heavy, step, cut, coupling):
    total = (0, 2*sign, 0)
    parent_energy = energy(heavy, total, step)
    volume = (2*math.pi)**3/math.prod(step)
    states = []
    bare = [0.]
    links = []
    for first in itertools.product(*(range(-c, c+1) for c in cut)):
        other = tuple(s-i for s, i in zip(total, first))
        if first > other or any(abs(j) > c for j,c in zip(other,cut)):
            continue
        e1, e2 = sorted((energy(light, first, step), energy(light, other, step)))
        states.append((first, other))
        bare.append(e1+e2-parent_energy)
        links.append(coupling/math.sqrt(8*parent_energy*volume*e1*e2*(1+int(first==other))))
    matrix = np.diag(bare)
    matrix[0,1:] = links
    matrix[1:,0] = links
    target = 1 + states.index(((-1, sign, 0), (1, sign, 0)))
    return matrix, states, parent_energy, target


def propagator(matrix, duration):
    energies, vectors = np.linalg.eigh(matrix)
    return (vectors * np.exp(-1j*duration*energies)) @ vectors.T


def compare_signs(light, heavy, step, cut, coupling, duration):
    hp, states, ep, i = build(1,light,heavy,step,cut,coupling)
    hm, reflected_states, em, j = build(-1,light,heavy,step,cut,coupling)
    indices = [0]
    for pair in states:
        mirror = tuple(sorted((nx,-ny,nz) for nx,ny,nz in pair))
        indices.append(1+reflected_states.index(mirror))
    assert ep == em and np.array_equal(hp,hm[np.ix_(indices,indices)])
    up, um = propagator(hp,duration), propagator(hm,duration)
    c = up[i,0]
    assert np.max(abs(up.conj().T @ up - np.eye(len(hp)))) < 1e-12
    assert max(abs(c-um[j,0]),abs(c-up[0,i]),abs(c-um[0,j])) < 2e-12
    eta = abs(c)**2
    remain = abs(up[0,0])**2
    other = math.fsum(abs(amp)**2 for k,amp in enumerate(up[:,0]) if k not in (i,0))
    assert abs(remain+other+eta-1) < 3e-12
    # Each accepted branch carries one packet in each x-directed port.
    forward = np.diag([c,um[j,0]])
    refusion = np.diag([up[0,i],um[0,j]])
    initial = np.array([0,1,1,0],complex)/math.sqrt(2)
    swap = np.eye(4)[[0,2,1,3]]
    # Four port states: the y signs of the two x-addressed children.
    encode = np.eye(4)[:,[0,3]]
    def kick(phase):
        flip = -1j*np.array([[0,np.exp(1j*phase)],[np.exp(-1j*phase),0]])
        return np.kron(flip,np.eye(2))
    single = encode.T @ kick(0) @ encode
    assert np.max(abs(single)) == 0
    responses = []
    for angle in (0, math.pi/4, math.pi/2):
        bragg_echo = encode.T @ kick(angle) @ kick(0) @ encode
        assert np.max(abs(bragg_echo + np.diag([np.exp(1j*angle),np.exp(-1j*angle)]))) < 1e-14
        final = np.kron(refusion @ bragg_echo @ forward, np.eye(2)) @ initial
        rho = np.outer(final,final.conj())
        success = np.trace(rho).real
        echo = np.trace(swap @ rho).real
        dephased = np.diag(np.diag(rho))
        assert abs(success - eta**2) < 2e-13
        assert abs(echo - eta**2*math.cos(2*angle)) < 2e-13
        assert abs(np.trace(swap @ dephased)) < 2e-13
        responses.append(dict(relative_grating_phase_over_pi=angle/math.pi,
                              all_input_symmetric_readout=roundnum((success+echo)/2),
                              all_input_antisymmetric_readout=roundnum((success-echo)/2)))
    return dict(states_per_total_momentum=len(hp), moving_parent_energy=roundnum(ep),
                bare_pair_minus_parent_energy=roundnum(hp[i,i]),
                target_contact_element=roundnum(hp[i,0]), one_parent_remaining=roundnum(remain),
                one_selected_pair=roundnum(eta), one_other_pair=roundnum(other),
                same_pair_round_trip_return=roundnum(eta**2),
                one_arm_single_flip_to_either_original_parent=roundnum(np.linalg.norm(single,2)**2),
                blind_signed_swap_after_irreversible_sign_page=0,
                two_bragg_pulses_on_one_child=responses), eta


def evaluate():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    old = json.loads((HERE.parent/'2151/results.json').read_bytes())
    calibration = json.loads((HERE.parent/'../archive_1855_1892/1867/results.json').read_bytes())
    assert list(old['mass_light']) == list(calibration['enclosed']['outer_mass'])
    light = calibration['mass_benchmark']
    step = cfg['mode_steps_xyz']
    duration, coupling = cfg['central_time'], cfg['coupling']
    rows = {}
    for label, heavy in [('common_addition',math.sqrt(light**2+3)),('common_scaling',2*light)]:
        central, eta = compare_signs(light,heavy,step,cfg['band_cutoffs'],coupling,duration)
        from_to = []
        for n in cfg['alternative_x_cutoffs']:
            cut = [n,*cfg['band_cutoffs'][1:]]
            candidate, _ = compare_signs(light,heavy,step,cut,coupling,duration)
            from_to.append([n,candidate['one_selected_pair'],candidate['same_pair_round_trip_return']])
        central['other_band_realizations_x_cut_one_pass_round_trip'] = from_to
        for mass in old['mass_light']+[light]:
            M = math.sqrt(mass**2+3) if label == 'common_addition' else 2*mass
            for q in (0.,1.,2.):
                dh = 2*math.sqrt(mass**2+step[0]**2+q*q)-math.sqrt(M*M+4*q*q)
                numerator = 4*(mass**2+step[0]**2)-M*M
                denom = 2*math.sqrt(mass**2+step[0]**2+q*q)+math.sqrt(M*M+4*q*q)
                assert abs(dh-numerator/denom) < 2e-15
        # Individual forward/reverse accepted isometries, including the apparatus,
        # each known to operator-norm accuracy eps in an independent comparison.
        delta = 2*cfg['optional_each_stage_norm_error']
        assert delta < eta
        central['optional_lower_upper_all_return_and_conditional_Bell_floor'] = [
            roundnum((eta-delta)**2), roundnum((eta+delta)**2), roundnum(1-(delta/(eta-delta))**2)]
        rows[label] = central
    return dict(light_mass=roundnum(light), periodic_lengths=[roundnum(2*math.pi/k) for k in step],
                no_vertex_pair_transfer=0, one_arm_grating_displacement_in_y_for_phase_inversion=roundnum(math.pi/(4*step[1])),
                predictions=rows)


if __name__ == '__main__':
    flags = argparse.ArgumentParser()
    flags.add_argument('--check',action='store_true')
    target = HERE/'results.json'
    raw = (json.dumps(evaluate(),ensure_ascii=False,indent=2)+'\n').encode()
    if flags.parse_args().check:
        assert raw == target.read_bytes(), 'frozen 2152 result differs'
    else:
        target.write_bytes(raw)
    print('2152 '+hashlib.sha256(raw).hexdigest()[:12])
