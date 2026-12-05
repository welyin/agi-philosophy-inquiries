"""A finite, fixed-energy reference for two sequential branches of the original birth map."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def pulse(hamiltonian):
    values, vectors = np.linalg.eigh(hamiltonian)
    return (vectors * np.exp(-.5j*math.pi*values)) @ vectors.conj().T


def emission(sign, reference, odd_pump=False):
    # Every basis vector has energy hbar*omega. The other charge spectators never move.
    hp = np.zeros((5,5))
    he = np.zeros((5,5))
    hp[1,0] = (reference if odd_pump else 1) / math.sqrt(2)
    hp[2,0] = (sign if odd_pump else 1) / math.sqrt(2)
    he[3,1], he[4,2] = reference, sign
    out = pulse(he+he.T) @ pulse(hp+hp.T) @ np.eye(5)[:,0]
    np.testing.assert_allclose(out[:3], 0, atol=1e-12)
    return out[3:]


def distinguishability(rho, sigma):
    return np.abs(np.linalg.eigvalsh(rho-sigma)).sum()/2


def state(vector):
    return np.outer(vector, vector.conj())


def calculate(config):
    r = config['calibrant_charge_sign']
    # Effective dipole example: the intermediate orbital phase cancels around both vertices.
    def radiative_loop(q, orbital_phase, permanent_difference):
        dipole = 0.7*np.exp(1j*orbital_phase)
        two_photon = q**2*dipole*permanent_difference
        one_photon = q*dipole.conjugate()
        return two_photon*one_photon
    for phase0 in (.2,1.1,2.7):
        assert np.isclose(radiative_loop(1.,phase0,.3),.147)
        assert np.isclose(radiative_loop(-1.,phase0,.3),-.147)
        assert radiative_loop(1.,phase0,0.) == 0
    outputs = np.column_stack([emission(s,r) for s in (1,-1)])
    odd = np.column_stack([emission(s,r,True) for s in (1,-1)])
    assert np.allclose(outputs.conj().T@outputs, np.eye(2))
    assert np.allclose(odd[:,0], odd[:,1])
    unknown_reference = [sum(state(emission(s,r0)) for r0 in (1,-1))/2 for s in (1,-1)]
    assert np.allclose(unknown_reference[0], unknown_reference[1])
    # Convert the two arms into addressed N input |minus s>. Optical swap exchanges a
    # one-photon amplitude with a same-frequency neutral excitation without a measurement.
    hadamard = np.array([[1,1],[1,-1]])/math.sqrt(2)
    flip = np.eye(2)[::-1]
    optical_write = np.zeros((4,4))
    optical_write[2:,:2] = flip @ hadamard
    capture = pulse(optical_write + optical_write.T)
    # After capture, use exactly the carrier route of 1968, in its initial direct-pair space.
    old = runpy.run_path(str(HERE/config['neutral_construction']))
    direct = np.eye(8)[:,[0,4]]
    route_h = old['product'](old['P0'],old['X'],old['I']) + old['product'](old['P1'],old['I'],old['X'])
    route = pulse(route_h)
    logical_pair = route @ direct
    from1917 = runpy.run_path(str(HERE.parent/'../archive_1893_1929/1917'/'check.py'))
    seed, y = from1917['verify_exact_group'](json.loads((HERE.parent/'../archive_1893_1929/1917'/'inputs.json').read_bytes()))
    original = np.kron(y.conj().T,y.conj().T) @ seed @ y
    expected = np.kron(np.eye(2),original) @ original
    sewn = np.zeros((8,2), dtype=complex)
    for i, sign in enumerate((1,-1)):
        captured = capture @ np.r_[outputs[:,i], np.zeros(2)]
        np.testing.assert_allclose(captured[:2], 0, atol=1e-12)
        charged_pair = logical_pair @ captured[2:]
        for j, physical_row in enumerate((2,5)):
            # The two physical orders (+,-),(-,+) occupy distinct positions and spin states.
            sewn[4*i+(1,2)[j],i] = charged_pair[physical_row]
    np.testing.assert_allclose(sewn.conj().T@sewn,np.eye(2),atol=1e-12)
    phase = np.vdot(expected,sewn)/2
    np.testing.assert_allclose(sewn,phase*expected,atol=1e-12)
    assert math.isclose(abs(phase),1.)
    low = config['one_arm_power_range'][0]
    marker = config['minimum_common_end_state_overlap']
    angle = config['relative_phase_error_rad']
    contrast = 2*math.sqrt(low*(1-low))*marker*math.cos(angle)
    same_odd = distinguishability(state(odd[:,0]),state(odd[:,1]))
    return {
        'one_photon_equal_prior_success':{
            'even_common_excitation_then_odd_emission':round((1+distinguishability(state(outputs[:,0]),state(outputs[:,1])))/2,12),
            'charge_odd_preparation_and_emission':round((1+same_odd)/2,12),
            'uncalibrated_balanced_reference_discarded':0.5,
            'fixed_analyser_worst_success_for_design':round((1+contrast)/2,10)},
        'same_total_energy_in_output_quanta':[1.,1.,1.,1.,1.],
        'example_two_level_absorption_emission_loop_in_fixed_units':[.147,-.147],
        'composed_original_birth_output_indices_in_sign_basis':np.argmax(np.abs(sewn),axis=0).tolist(),
        'physical_vs_recursive_isometry_error':round(float(np.linalg.norm(sewn-phase*expected)),12),
        'added_full_sign_record_then_discarded_balanced_partner_fidelity':.5,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    testing = parser.parse_args().check
    data = calculate(json.loads((HERE/'inputs.json').read_bytes()))
    wire = json.dumps(data,indent=2)+'\n'
    path = HERE/'results.json'
    if testing:
        assert data == json.loads(path.read_bytes())
    else:
        path.write_text(wire,encoding='utf8')
    print('1970 primary',hashlib.sha256(wire.encode()).hexdigest()[:12])
