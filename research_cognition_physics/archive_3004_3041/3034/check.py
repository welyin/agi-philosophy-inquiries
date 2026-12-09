"""Close every physical ring mode and predict a distant spin phase from force transfer."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def ring_spectrum(sites, mass, cell):
    k = 2 * np.pi * np.arange(sites) / sites
    return k, np.hypot(mass, 2 * np.sin(k / 2) / cell)


def train_frequencies(omega, spacing):
    coefficients = np.ones(1)
    for frequency in omega[:len(omega) // 2 + 1]:
        coefficients = np.convolve(coefficients, [1, -2 * np.cos(frequency * spacing), 1])
    return coefficients / np.max(abs(coefficients))


def phase_at(distance, k, omega, c, spacing, delay, width):
    centers = spacing * np.arange(len(c))
    differences = (centers[:, None] + delay - centers).ravel()
    area_product = (c[:, None] * c).ravel()
    window = np.sinc(omega * width / (2 * np.pi))**2
    retarded = (np.sin(abs(differences[:, None]) * omega)
                @ (window * np.cos(k * distance) / omega)) / len(k)
    # In each of two calibration runs only the later source acts as receiver.
    forward = np.dot(area_product[differences > 0], retarded[differences > 0])
    reverse = np.dot(area_product[differences < 0], retarded[differences < 0])
    return float(forward), float(reverse)


def branch_energy(distance, signs, k, omega, c, cfg):
    """Track free-field excitation during the exact piecewise constant force protocol."""
    spacing, delay, width = (cfg[name] for name in ('spacing', 'delay', 'width'))
    events = []
    for i, coeff in enumerate(c):
        for position, shift, sign in ((0, 0, signs[0]), (distance, delay, signs[1])):
            start = spacing * i + shift
            impulse = coeff * sign * np.exp(-1j * k * position) / np.sqrt(len(k))
            events.append((start, impulse))
    alpha = np.zeros(len(k), dtype=complex)
    samples = []
    work = 0.0
    for start, impulse in sorted(events, key=lambda item: item[0]):
        before = np.sum(omega * abs(alpha)**2)
        for offset in (width/2, width):
            unit = (np.exp(1j * omega * (start + offset/2))
                    * np.sinc(omega * offset/(2*np.pi)) / np.sqrt(2 * omega))
            later = alpha + 1j * impulse * (offset / width) * unit
            samples.append(float(np.sum(omega * abs(later)**2)))
        # -f q is switched on and off; the physical work is f times endpoint displacement.
        site_factor = impulse.conj() * np.exp(-1j * omega * start)
        q_start = 2 * np.real(np.sum(site_factor * alpha / np.sqrt(2 * omega)))
        q_end = 2 * np.real(np.sum(site_factor * np.exp(-1j*omega*width)
                                   * later / np.sqrt(2 * omega)))
        work += (q_end - q_start) / width
        assert abs((q_end - q_start) / width - (samples[-1] - before)) < 2e-12
        alpha = later
    assert abs(work) < 1e-11
    return {'largest_sampled_work_stored': max(samples),
            'final_excitation': float(np.sum(omega * abs(alpha)**2)),
            'net_work': float(work)}


def compute(cfg):
    old = json.loads((HERE / cfg['ring']).read_bytes())
    n, m = 2 * old['base_cells'], old['mass']
    k, omega = ring_spectrum(n, m, old['cell_length'])
    h, delay, width = (cfg[name] for name in ('spacing','delay','width'))
    assert width < min(delay, h-delay)
    c = train_frequencies(omega, h)
    assert len(c) == cfg['slots'] and cfg['source_gain'] == 1
    residual = max(abs(np.exp(1j * np.outer(omega, h*np.arange(len(c)))) @ c))
    assert residual < 1e-12
    separations = [cfg['calibrated_distance'], *cfg['held_out_distances']]
    phase = {}
    for d in separations:
        forward, reverse = phase_at(d, k, omega, c, h, delay, width)
        phase[d] = (forward + reverse) / 2
        assert abs(forward - reverse) < 1e-12
    ref = phase[cfg['calibrated_distance']]
    assert ref > 0
    gain_lo, gain_hi = np.array(cfg['training_response']) / ref
    L = float(sum(abs(c)))
    error_area = len(c) * cfg['absolute_pulse_area_error']
    jitter = cfg['absolute_center_time_error']
    assert width + 2*jitter < min(delay, h-delay)
    # Worst-case product error in the retarded kernel and play/record timing.
    phase_uncertainty = (error_area*L*(1+gain_hi) + error_area**2) / (2*m)
    phase_uncertainty += gain_hi * L**2 * jitter
    displacement = (2*error_area + (1+gain_hi)*L*max(omega)*jitter) / math.sqrt(2*m)
    occupation = cfg['initial_excess_energy_bound']/m
    partner_bound = displacement*(math.sqrt(occupation)+math.sqrt(occupation+1))
    rows = {}
    for d in separations:
        phi = phase[d]
        box = sorted([gain_lo*phi, gain_hi*phi])
        box = [box[0]-phase_uncertainty, box[1]+phase_uncertainty]
        assert box[0]*box[1] > 0 and max(abs(x) for x in box) < math.pi/4
        fidelity_lower = (1 + min(abs(math.sin(2*x)) for x in box)) / 2
        rows[str(d)] = {'transfer': phi, 'cross_phase_range': box,
                        'ideal_bell_overlap': (1+abs(math.sin(2*phi)))/2,
                        'signed_YZ_at_unit_gain': -math.sin(2*phi),
                        'certified_bell_overlap_after_readout':
                        fidelity_lower-partner_bound-cfg['projector_readout_total_error']}
    assert all(rows[str(d)]['certified_bell_overlap_after_readout'] > .5
               for d in cfg['held_out_distances'])
    work = {str(z):branch_energy(3, (1,z), k, omega, c, cfg) for z in (-1,1)}
    return {'pulse_areas':c.tolist(),'duration':(len(c)-1)*h+delay+width,
            'closure_residual':float(residual),'calibrated_gain':[gain_lo,gain_hi],
            'force_area_sum_each':L,'max_phase_bias':phase_uncertainty,
            'max_sum_residual_displacements':displacement,
            'residual_displacement_trace_bound_at_actual_angle':partner_bound,
            'joint_trace_bound_at_same_gain_nominal_angle':partner_bound+math.sin(phase_uncertainty),
            'separation_results':rows, 'nominal_vacuum_ledger_at_three':work,
            'all_times_nominal_vacuum_excitation_upper_bound':(2*L)**2/2}


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key], b[key])
    else:
        np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-10)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--write',action='store_true')
    group.add_argument('--check',action='store_true')
    args = parser.parse_args()
    output = compute(json.loads((HERE/'inputs.json').read_bytes()))
    path = HERE/'results.json'
    if args.write:
        with path.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(output,indent=2,allow_nan=False)+'\n')
    else:
        compare(output,json.loads(path.read_bytes()))
        print('3034 closed motion, two-port phase, old partner and work reproduced.')
