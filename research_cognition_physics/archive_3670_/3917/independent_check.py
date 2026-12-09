"""Independent published sideband and storage-response check for round 3917."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def storage_readback(survival):
    # Basis |g0>, |g1>, |e0>, |e1>. The blue gate exchanges |g0> and |e1>.
    blue = np.eye(4, dtype=complex)
    blue[[0, 3], [0, 3]] = 0
    blue[[3, 0], [0, 3]] = -1j
    flip = np.kron(np.array([[0, 1], [1, 0]]), np.eye(2))
    initial = np.diag([1., 0., 0., 0.])
    write = flip @ blue
    stored = write @ initial @ write.conj().T
    np.testing.assert_allclose(stored, np.diag([0., 1., 0., 0.]))
    keep = np.kron(np.eye(2), np.diag([1., math.sqrt(survival)]))
    loss = np.kron(np.eye(2), [[0., math.sqrt(1 - survival)], [0., 0.]])
    waited = keep @ stored @ keep.conj().T + loss @ stored @ loss.conj().T
    read = blue @ flip
    end = read @ waited @ read.conj().T
    np.testing.assert_allclose(end, np.diag([survival, 0., 1. - survival, 0.]), atol=1e-14)
    return float(end[0, 0].real + end[1, 1].real)


def calculate(inputs):
    qubit = np.array(inputs['qubit_GHz'])
    mode = qubit + inputs['mode_minus_qubit_GHz']
    pump = (qubit + mode) / inputs['blue_drive_photons']
    t_rabi = inputs['rabi_fit_photon_lifetime_us'][-1]
    t_stored = inputs['storage_fit_long_mode_lifetime_us']
    delay = inputs['comparison_delay_us']
    estimate = storage_readback(math.exp(-delay / t_rabi))
    comparison = storage_readback(math.exp(-delay / t_stored))
    occupation = np.array(inputs['occupation_before_blue_pulse'])
    ratio = np.sqrt(occupation + 1)
    quality = 2 * math.pi * mode[-1] * 1000 * t_stored
    return {
        'cavity_mode_GHz_from_detuning': mode.tolist(),
        'two_photon_pump_bare_center_GHz': pump.tolist(),
        'ideal_vacuum_pi_pulse_ns': (500 / np.array(inputs['rabi_MHz'])).tolist(),
        'ideal_ground_readback_after_1us_using_rabi_fit': estimate,
        'ideal_ground_readback_after_1us_using_storage_fit': comparison,
        'absolute_difference_in_implied_survival': abs(estimate - comparison),
        'storage_minus_rabi_lifetime_relative_to_rabi': t_stored / t_rabi - 1,
        'Q_from_storage_fit': quality,
        'Q_difference_relative_to_reported': quality / inputs['reported_storage_Q'] - 1,
        'ideal_rabi_ratio_at_fixed_sideband_amplitude': ratio.tolist(),
        'ideal_excitation_at_fixed_vacuum_pi_pulse': (np.sin(math.pi * ratio / 2) ** 2).tolist(),
        'charge_marginal_trace_distance_pair_vs_hidden_at_full_transfer': 0.,
        'target_field_trace_distance_pair_vs_hidden_at_full_transfer': 1.,
    }


def verify_hidden_mode():
    # |charge,target,hidden>; both modes have the same energy quantum.
    def partials(indices):
        psi = np.zeros((2, 2, 2), complex)
        psi[indices] = 1
        return np.einsum('abc,dbc->ad', psi, psi.conj()), np.einsum('abc,adc->bd', psi, psi.conj())

    cq, cf = partials((1, 1, 0))
    hq, hf = partials((1, 0, 1))
    assert np.linalg.norm(cq - hq, ord='nuc') / 2 == 0.
    assert np.linalg.norm(cf - hf, ord='nuc') / 2 == 1.


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    verify_hidden_mode()
    for survival_probability in (0., 0.25, 0.5, 1.):
        storage_readback(survival_probability)
    result = calculate(json.loads((HERE / 'independent_inputs.json').read_text(encoding='utf8')))
    destination = HERE / 'independent_results.json'
    if args.check:
        reference = json.loads(destination.read_text(encoding='utf8'))
        assert result.keys() == reference.keys()
        for key, value in result.items():
            np.testing.assert_allclose(value, reference[key], rtol=5e-13, atol=1e-14)
        print('3917 independent: two-photon work, storage/readback and target-field identification verified.')
    else:
        destination.write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')
