"""Exchange of a calibrated single SAW packet. Run --write once, or --check."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def endpoints(x, spread):
    return (x - spread, x + spread)


def coherence(p, ent_fid, dark):
    return (4 * ent_fid - 1 + dark - p) / (2 * math.sqrt(p))


def predict(p, overlap, dark):
    return (1 - dark + p + 2 * math.sqrt(p) * overlap) / 4


def compute(data):
    travel = data['echo_fig6']
    t = travel['length_m'] / travel['group_velocity_m_s']
    surv = math.exp(-t * 1e6 / travel['population_lifetime_us'])
    ports = data['fig2_two_optimized_protocols']
    u, b = ports['uni'], ports['bi']
    limits = data['sensitivity_assumptions_not_reported_error']
    dp, g_max = (
        limits['population_half_width'], limits['ground_to_excited_upper'])
    ref = coherence(u['p'], u['Fe'], 0)
    extrap = predict(b['p'], ref, 0)
    fitted = {}
    for key, v in ports.items():
        vals = [coherence(p, f, dark)
                for p, f, dark in itertools.product(endpoints(v['p'], dp),
                endpoints(v['Fe'], v['F_error']), (0, g_max))]
        fitted[key] = [min(vals), max(vals)]
    band = [predict(p, overlap, dark)
            for p, overlap, dark in itertools.product(endpoints(b['p'], dp),
            fitted['uni'], (0, g_max))]
    gap = min(band) - b['Fe'] - b['F_error']
    assert gap > 0.06 and fitted['bi'][1] < fitted['uni'][0]
    assert abs(surv - math.exp(-travel['length_m'] *
                              travel['printed_population_attenuation_m_inv'])) < 0.001
    energy = data['physical_constants']['planck_J_s'] * u['GHz'] * 1e9
    corrected = data['fig3_other_protocol']['assignment_corrected_bell']
    return {'flight_ns': t * 1e9, 'echo_ns': 2 * t * 1e9,
            'flight_survival': surv, 'intrinsic_population_alpha_m_inv':
            1e6 / (travel['population_lifetime_us'] * travel['group_velocity_m_s']),
            'residual_port_efficiency_uni': u['p'] / surv,
            'equal_splitter_prediction_using_uni_population': u['p'] / 4,
            'bidirectional_nonrouting_factor_relative_to_unidirectional': 4*b['p']/u['p'],
            'phase_aligned_pure_attenuation_process_fidelities':
            [predict(v['p'], 1, 0) for v in (u,b)],
            'real_coherence_normalized_by_sqrt_population_at_zero_dark':
            [ref, coherence(b['p'], b['Fe'], 0)],
            'normalized_coherence_boxes_including_dark': fitted,
            'pred_bi_from_uni_overlap': extrap, 'bi_prediction_outer': [min(band), max(band)],
            'minimum_bi_fidelity_gap_in_registered_rectangle': gap,
            'fixed_phase_if_no_dephasing_bi_radians': math.acos(coherence(b['p'],b['Fe'],0)),
            'bell_extra_real_overlap_ratio_corrected_if_otherwise_ideal':
            coherence(u['p'], corrected, 0)/ref,
            'energy_per_uni_phonon_J': energy, 'mean_received_energy_aJ_per_e_input':
            1e18 * u['p'] * energy,
            'canonical_crystal_momentum_kg_m_s_if_phase_equals_group': energy /
            travel['group_velocity_m_s']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group(required=True)
    opt.add_argument('--check', action='store_true')
    opt.add_argument('--write', action='store_true')
    args = parser.parse_args()
    result = compute(json.loads((HERE / 'inputs.json').read_bytes()))
    # Decimal text precision also makes independent Python libm implementations comparable.
    expected = json.loads(json.dumps(result), parse_float=lambda x: round(float(x), 38))
    dest = HERE / 'results.json'
    if args.write:
        with dest.open('x', encoding='utf8', newline='\n') as f:
            f.write(json.dumps(expected, indent=2, allow_nan=False) + '\n')
    else:
        assert expected == json.loads(dest.read_bytes())
        print('3050 acoustic flight, attenuation, channel and held-out coherence verified.')
