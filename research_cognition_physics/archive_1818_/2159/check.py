"""Conditional entanglement left in a named pair after destructive early detections."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def decoded_bell_effect(n):
    """Explicit Kraus readout of the first n-2 photons, with all signs retained."""
    signs = 2 ** (n - 2)
    effect = np.zeros((4 * signs, 4 * signs))
    for outcome in range(signs):
        read = np.array([(-1) ** ((outcome & i).bit_count()) for i in range(signs)])
        bell = np.array([1, 0, 0, (-1) ** outcome.bit_count()]) / np.sqrt(2)
        v = np.kron(read / np.sqrt(signs), bell)
        effect += np.outer(v, v)
    return effect


def steered_statistics():
    """Compare early detection with a late measurement, including unequal loss and success filtering."""
    # Input indices are photon R, emitter Q. Independent trace-decreasing later operation Q -> AB.
    ket = np.array([0.6, 0, 0, 0.8j])
    source = np.outer(ket, ket.conj())
    converter = np.array([[0.8, 0], [0, 0.2j], [0, 0], [0, 0.6]])
    joint_conversion = np.kron(np.eye(2), converter)
    late = joint_conversion @ source @ joint_conversion.conj().T
    for angle in (0.0, 0.52, 1.13):
        axis = np.array([np.cos(angle), np.sin(angle) * np.exp(0.37j)])
        other = np.array([-axis[1].conjugate(), axis[0]])
        for efficiency, direction in ((0.68, axis), (0.87, other)):
            early = np.kron(np.sqrt(efficiency) * direction.conj()[None, :], np.eye(2))
            post = early @ source @ early.conj().T
            early_then_emit = converter @ post @ converter.conj().T
            late_read = np.kron(np.sqrt(efficiency) * direction.conj()[None, :], np.eye(4))
            assert np.allclose(early_then_emit, late_read @ late @ late_read.conj().T)
    # With access to the early sign, a classical controller can prepare either Bell phase.
    # That apparatus can reproduce the X-sign/late-Bell correlation without a surviving R.
    phases = np.array([[1, 0, 0, s] for s in (1, -1)]) / np.sqrt(2)
    assert np.allclose(phases @ phases.T, np.eye(2))


def run():
    published = json.loads((HERE / 'inputs.json').read_text(encoding='utf8'))['published_summary']
    for n in range(3, 7):
        effect = decoded_bell_effect(n)
        ghz = np.zeros(2**n)
        ghz[[0, -1]] = 1 / np.sqrt(2)
        minus = ghz.copy()
        minus[-1] *= -1
        diff = effect - np.outer(ghz, ghz)
        assert np.allclose(effect @ effect, effect)
        assert np.isclose(np.trace(effect), 2**(n-2))
        assert np.linalg.eigvalsh(diff)[0] >= -2e-14
        assert np.isclose(minus @ effect @ minus, 0)
    steered_statistics()
    f = published['ghz_fidelity_lower_estimate']
    se = published['one_standard_error']
    rate = published['specific_figure4_coincidences'] / published['figure4_hours']
    return {
        'reported_14_fold_fidelity_bound_point_estimate': f,
        'conditional_last_pair_Bell_lower_from_same_witness': f,
        'conditional_last_pair_negativity_lower_point': round(f - 0.5, 4),
        'lower_Bell_if_witness_input_reduced_by_two_reported_errors': round(f - 2*se, 4),
        'specific_14_fold_rate_per_wall_hour': round(rate, 8),
        'seconds_per_14_fold_in_rate_run': round(3600 / rate, 8),
        'fitted_efficiency_power_14_excludes_retries_and_duty': round(
            published['fitted_single_photon_generation_and_detection']**published['ghz_photons'], 12),
        'all_middle_X_signs_retained_in_decoder': True,
        'physical_early_photon_available_after_later_emissions_in_recorded_run': False
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = run()
    if args.check:
        assert result == json.loads((HERE / 'results.json').read_text(encoding='utf8'))
        print('early destructive trigger, all-sign decoder and published denominators verified')
    else:
        print(json.dumps(result, indent=2))
