"""Static spectra and scattering at an interface with a finite, dressed mediator."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def coupling(c, rate, nu):
    target = rate * c * c
    return np.sign(c) * np.sqrt(target * (nu + target))


def lowering(force, nu):
    return 2 * force**2 / (np.hypot(nu, 2 * force) + nu)


def lead_root(onsite, energy, hopping):
    x = (onsite - energy) / (2 * hopping)
    if abs(x) <= 1:
        return x + 1j * np.sqrt(max(0.0, 1 - x * x))
    return 1 / (x + np.copysign(np.sqrt(x * x - 1), x))


def interface(forces, nu, base, hopping, energy):
    """Solve amplitudes including evanescent modes. Left spin ground energy is zero."""
    force = np.array(forces, dtype=float)
    left_splittings = np.hypot(nu, 2 * force)
    gap = base + sum(lowering(force, nu))
    left_levels = []
    right_levels = []
    rotation = np.ones((1, 1))
    for f in force:
        angle = np.arctan2(2*f, nu) / 2
        rotation = np.kron(rotation, [[np.cos(angle), np.sin(angle)],
                                      [-np.sin(angle), np.cos(angle)]])
    for bits in itertools.product((0, 1), repeat=len(force)):
        left_levels.append(np.dot(bits, left_splittings))
        right_levels.append(gap + sum(bits) * nu)
    z_l = np.array([lead_root(x, energy, hopping) for x in left_levels])
    z_r = np.array([lead_root(x, energy, hopping) for x in right_levels])
    # Boundary values are incoming + reflected at site 0 and outgoing at site 1.
    system = np.block([[np.diag(1/z_l), -rotation.T],
                       [-rotation, np.diag(1/z_r)]])
    incident = np.zeros(len(system), complex)
    incident[0] = 1/z_l[0] - z_l[0]
    psi_l, transmitted = np.split(np.linalg.solve(system, incident), 2)
    reflected = psi_l.copy()
    reflected[0] -= 1
    t = np.sum(z_r.imag * abs(transmitted)**2) / z_l[0].imag
    r = np.sum(z_l.imag * abs(reflected)**2) / z_l[0].imag
    assert abs(t+r-1) < 2e-12
    return float(t), float(gap)


def main():
    p = json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    nu, rate = p['nu_over_h_Hz'], p['lambda_Hz']
    source = json.loads((HERE/p['incident']).read_text(encoding='utf8'))['proposal']
    base, hopping, energy = p['base_gap_Hz'], p['source_hopping_Hz'], p['energy_over_h_Hz']
    assert (base, hopping, rate) == (source['base_latch_gap_over_h_Hz'],
        source['source_hopping_over_h_Hz'], source['field_step_over_h_Hz'])
    groups = p['segmented_spin_groups']
    cases = []
    for bits in itertools.product((0, 1), repeat=9):
        if any(x*y for x,y in zip(bits,bits[1:])):
            continue
        bonds = [c for c, d in zip(range(-4, 5), bits) if d]
        forces = [sum(coupling(c,rate,nu) for c in bonds if c in group)
                  for group in groups]
        single = interface([sum(forces)],nu,base,hopping,energy)
        # Inert spin factors never change from their ground level.
        grouped = interface([f for f in forces if f] or [0],nu,base,hopping,energy)
        assert abs(grouped[1]-base-rate*sum(c*c for c in bonds)) < 1e-12
        if len(bonds)<=1:
            np.testing.assert_allclose(single,grouped,rtol=0,atol=1e-13)
        cases.append(dict(bonds=bonds,collective_T_and_gap=list(single),
                          segmented_T_and_gap=list(grouped)))
    assert len(cases)==89
    by_bonds = {tuple(v['bonds']):v for v in cases}
    hit = by_bonds[tuple(p['unseen_configuration'])]
    ground_overlap = nu/(nu+2*rate*4**2)
    readout = json.loads((HERE/p['observation']).read_text(encoding='utf8'))
    weights = readout['three_published_windows']['1.2']['level_weights_including_vacuum']
    weights = np.array(weights,dtype=float) / sum(weights)
    one_pair = np.array([by_bonds[(c,)]['collective_T_and_gap'] for c in range(5)])
    linear_g = coupling(1,rate,nu)
    # The mirror pair cancels its force exactly in the collective arm, so the
    # scalar four-Hz channel also inherits the archived packet transmission bound.
    old_spectrum = json.loads((HERE/p['incident_spectral_bounds']).read_text(encoding='utf8'))
    x=np.arange(-source['half_chain_sites'],source['half_chain_sites']+1)
    packet=np.exp(-((x-source['gaussian_center_site'])/(2*source['gaussian_rms_sites']))**2
                  +1j*source['incident_k']*x)
    packet[x>0]=0
    packet/=np.linalg.norm(packet)
    moment_packet=np.pad(packet,3)
    for _ in range(3):
        moment_packet=-hopping*(np.roll(moment_packet,1)+np.roll(moment_packet,-1))
    sixth=float(np.vdot(moment_packet,moment_packet).real)
    error=source['absolute_local_gap_calibration_error_Hz']
    first_open=hit['segmented_T_and_gap'][1]-2*hopping-error
    assert first_open>0
    packet_bounds={
        'incident_sixth_moment_Hz6':sixth,
        'grouped_lowest_possible_open_incident_energy_Hz':first_open,
        'grouped_transmission_upper_bound':sixth/first_open**6,
        'collective_transmission_lower_conservatively_rounded':float(np.floor(1e5*
            old_spectrum['finite_source']['asymptotic_T_lower_with_gap_and_energy_uncertainty'][0])/1e5)}
    return dict(total_states=len(cases), single_pair_T=one_pair[:,0].tolist(),
                single_pair_gaps_Hz=one_pair[:,1].tolist(),
                absolute_gap_disagrees_configs=sum(abs(c['collective_T_and_gap'][1]-
                    c['segmented_T_and_gap'][1])>1e-8 for c in cases),
                mean_loss_over_h_Hz_at_incident_band_center=float(weights@(one_pair[:,0]*one_pair[:,1])),
                unshaped_linear_profile_gap_at_far_Hz=base+lowering(4*linear_g,nu),
                chosen_profile_at_4_Hz=coupling(4,rate,nu),
                unseen_pair=hit, asymptotic_finite_bandwidth_mirror_pair=packet_bounds, remote_dressed_spin_overlap=ground_overlap,
                two_mirror_inputs_matter_partner_Bell_fidelity_before=(1+ground_overlap)/2,
                all_89=cases)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    ans=main()
    target=HERE/'results.json'
    if args.check:
        old=json.loads(target.read_text(encoding='utf8'))
        def compare(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a: compare(a[k],b[k])
            elif isinstance(a,list) and a and isinstance(a[0],dict):
                assert len(a)==len(b)
                for x,y in zip(a,b): compare(x,y)
            else: np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-11)
        compare(ans,old)
        print("3866 checked: all 89 states, open-channel flux, and held-out two-pair contrast")
    else:
        target.write_text(json.dumps(ans,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
