"""A finite co-located pump for two color-singlet quark-antiquark sources."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def read(path):
    return json.loads((BASE / path).read_text(encoding='utf-8-sig'))


def collective(pairs):
    plus = np.diag([math.sqrt((pairs-j)*(j+1)) for j in range(pairs)], k=-1)
    return plus + plus.T, np.diag(np.arange(pairs+1, dtype=float))


def resolved_spectrum(centered, initial, one):
    """Resolve the near-zero doublet locally before accumulating its long phases."""
    spectral, vectors = np.linalg.eigh(centered)
    core = [initial, one]
    rest = np.ones(len(spectral), dtype=bool)
    rest[core] = False
    core_matrix = centered[np.ix_(core, core)]
    outer_energy, outer_modes = np.linalg.eigh(centered[np.ix_(rest, rest)])
    couplings = centered[np.ix_(core, rest)] @ outer_modes
    slow_indices = sorted(np.argsort(abs(spectral))[:2])
    estimates = np.linalg.eigvalsh(core_matrix)
    # With the two registered drives both roots are well separated from the
    # poles; the Schur derivative norm bounds the iteration's Lipschitz factor.
    outer_gap = min(abs(outer_energy))
    radius = 2 * max(abs(estimates))
    assert radius < outer_gap
    assert (np.linalg.norm(couplings, 2) / (outer_gap - radius)) ** 2 < .1
    for branch, idx in enumerate(slow_indices):
        energy = estimates[branch]
        for _ in range(16):
            denominators = energy - outer_energy
            schur = core_matrix + (couplings / denominators) @ couplings.T
            roots, core_modes = np.linalg.eigh(schur)
            energy = roots[branch]
        assert abs(energy) < radius
        direction = core_modes[:, branch]
        state = np.empty(len(spectral))
        state[core] = direction
        state[rest] = outer_modes @ ((couplings.T @ direction) / (energy - outer_energy))
        state /= np.linalg.norm(state)
        assert np.linalg.norm(centered @ state - energy * state) < 1e-12
        spectral[idx] = energy
        vectors[:, idx] = state
    return spectral, vectors


def full_pulse(masses, momentum, frac, target, pairs):
    """Exact symmetry sector reached from vacuum, including all pump and pair occupations."""
    levels = pairs+1
    pair_x, pair_n = collective(pairs)
    unit = np.eye(levels)
    excitation = [math.hypot(momentum, m) for m in masses]
    hfree = np.zeros((levels**2,)*2)
    coupling = hfree.copy()
    for idx, (m,e) in enumerate(zip(masses,excitation)):
        norm = (2*m/e*pair_n + momentum/e*pair_x)*m
        if idx == 0:
            hfree += np.kron(2*e*pair_n,unit)
            coupling += np.kron(norm,unit)
        else:
            hfree += np.kron(unit,2*e*pair_n)
            coupling += np.kron(unit,norm)
    omega = 2*excitation[target]
    centered = np.block([[hfree - omega*np.eye(levels**2), frac*coupling],
                         [frac*coupling, hfree]])
    initial = levels**2
    one = levels if target == 0 else 1
    wrong = 1 if target == 0 else levels
    t = math.pi/(2*math.sqrt(pairs)*frac*masses[target]*momentum/excitation[target])
    spectral, vec = resolved_spectrum(centered, initial, one)
    evolution = np.exp(-1j*spectral*t)
    final = vec@(evolution*vec[initial,:])
    bra_from_reverse = vec[initial,:]@(evolution*vec[one,:])
    assert abs(bra_from_reverse-final[one])<1e-10
    assert abs(float(abs(final)@abs(final))-1)<1e-10
    bright = final[one]
    prob_right, prob_wrong, prob_empty = abs(bright)**2, abs(final[wrong])**2, abs(final[initial])**2
    retained = np.ones(len(final), dtype=bool)
    retained[[initial, one, wrong]] = False
    other_probability = float(np.vdot(final[retained], final[retained]).real)
    return dict(fractional_drive=frac, bright_probability=float(prob_right),
                selected_port_probability=float(prob_right/4), wrong_flavor_single_pair_pump_empty=float(prob_wrong),
                initial_pump_full_vacuum=float(prob_empty),
                other_pump_or_multipair_probability=other_probability,
                selected_centered_amplitude=[float(bright.real/2), float(bright.imag/2)],
                real_reciprocity_residual=float(abs(bra_from_reverse-bright)))


def compute():
    data=read('inputs.json')
    masses=list(data['masses_GeV'].values())
    p=data['momentum_abs_GeV']
    dirs=len(data['signs_of_momentum'])
    helicities=len(data['helicities'])
    colors=data['color_dimension']
    pairs=dirs*helicities*colors
    assert dirs==helicities==2 and colors==3 and len(masses)==2
    up_calib=read(data['up_mass_calibration'])['working_mu_msbar_2GeV_GeV'][0]
    assert up_calib==masses[0]
    frac=data['common_fractional_mass_drive']
    energy=[math.hypot(p,m) for m in masses]
    # Both flavors conserve their net quark number on the entire admitted sector.
    shellgap=min(2*min(energy), 2*(max(energy)-min(energy)), 4*min(energy)-2*max(energy))
    assert shellgap>0
    v=2*pairs*frac*sum(masses)
    tasks={}
    for idx,(name,m) in enumerate(zip(('u','d'),masses)):
        om=2*energy[idx]
        gain=math.sqrt(pairs)*frac*m*p/energy[idx]
        t=math.pi/(2*gain)
        delta=2*v*(1+t*v)/shellgap
        amp=1/math.sqrt(dirs*helicities)
        lo,hi=max(0,amp-delta)**2,min(1,amp+delta)**2
        eta=data['meter_error_half_diamond_per_direction']
        # Physical precision numerical exponentials over many scale-separated periods
        # are a consistency check only; the shell proof gives the certified interval.
        physical=full_pulse(masses,p,frac,idx,pairs)
        stress=full_pulse(masses,p,data['stress_drive'],idx,pairs)
        assert lo < physical['selected_port_probability'] < hi
        assert 0 < stress['wrong_flavor_single_pair_pump_empty'] < .5
        tasks[name]=dict(pump_gap_GeV=om, collective_coupling_GeV=gain,
                         rotation_angle=math.pi/2, time_GeV_inverse=t, time_s=t*data['hbar_GeV_s'],
                         centered_ideal_selected_amplitude=[0.,-amp],
                         selected_amplitude_disk_radius=delta, relative_phase_bound_rad=math.asin(delta/amp),
                         spin_orbital_flag_probability_interval=[lo,hi],
                         selected_then_vacuum_return_lower=lo**2,
                         wrong_flavor_pump_empty_upper=delta**2,
                         meter_included_single_ticket_lower=lo-eta,
                         actual_density_pulse_numerical=physical, deliberately_stronger_drive=stress)
    return dict(tasks=tasks, admitted_shell_gap_GeV=shellgap, global_perturbation_norm_bound_GeV=v,
                vacuum_tadpole_m_sum_GeV=-pairs*sum(m*m/e for m,e in zip(masses,energy)),
                two_flavor_collective_dimension=2*(pairs+1)**2, minimum_pulse_joint_u_then_d=math.prod(
                    r['spin_orbital_flag_probability_interval'][0] for r in tasks.values()),
                two_pairs_then_pair_spin_singlet_lower=0.5*math.prod(
                    r['spin_orbital_flag_probability_interval'][0] for r in tasks.values()),
                three_pairs_plus_q12_spin_singlet_lower={
                    tri: 0.5*math.prod(tasks[f]['spin_orbital_flag_probability_interval'][0] for f in tri)
                    for tri in ('udu','dud')},
                p_zero_pair_rate=0.0, up_down_high_scale_yukawa_anchors=[
                    read(data['high_scale_mass_labels'])[k][0] for k in ['up','down']])


def compare(a, b, numerical=False):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(
            compare(a[k], b[k], numerical or k in
                    ('actual_density_pulse_numerical', 'deliberately_stronger_drive'))
            for k in a)
    if numerical:
        return bool(np.allclose(a, b, rtol=2e-10, atol=2e-12))
    return bool(np.allclose(a, b, rtol=2e-12, atol=1e-28))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    current=compute()
    out=BASE/'results.json'
    if args.write:
        out.write_text(json.dumps(current,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    if args.check or not args.write:
        assert compare(current,read('results.json'))
    print('2852 fixed spin/direction single-use guarantees:',
          *(r['spin_orbital_flag_probability_interval'][0] for r in current['tasks'].values()))
