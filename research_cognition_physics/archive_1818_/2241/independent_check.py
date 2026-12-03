"""Independent 94Ru timing, cascade recoil and event-selection check, c=1."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


def recoil(mass, gaps):
    last_gap, total = gaps[-1], sum(gaps)
    final_rapidity = math.log1p(last_gap/mass)
    boost = math.log1p((total-last_gap)/(mass+last_gap))
    p_lo = mass * math.sinh(max(0, final_rapidity-boost))
    p_hi = mass * math.sinh(final_rapidity+boost)
    def kinetic_eV(p):
        return 1000*p*p/(math.hypot(p, mass)+mass)
    return p_lo, p_hi, kinetic_eV(p_lo), kinetic_eV(p_hi)


def conditional_age(rate, window, events):
    denom = math.expm1(rate*window)
    mean = 1/rate-window/denom
    variance = 1/rate**2-window**2*(denom+1)/denom**2
    return [round(mean, 6), round(math.sqrt(variance/events), 6)]


def solve():
    gaps = [146, 311, 756, 1431]  # rounded nominal level gaps, keV
    mass = 87455000.  # representative bare rest energy, keV
    lap_ns, gamma = 670.95, 1.302
    p_lo, p_hi, k_lo, k_hi = recoil(mass, gaps)
    # Rest-frame collinear first three photons emitted to +,+,-.
    m8, m4, m2 = mass+sum(gaps), mass+sum(gaps[2:]), mass+gaps[-1]
    y2 = math.log1p((m4-m2)/m2)-math.log1p((m8-m4)/m4)
    p2 = m2*math.sinh(y2)
    extra = p2*p2/(math.hypot(m2, p2)+m2)
    pair_energy = gaps[-1]+extra
    pair_mass = math.sqrt(pair_energy**2-p2**2)
    assert pair_mass > 2*511 and 210 < p_lo < 220 < p_hi
    worst = min(recoil(mass, [v+d for v,d in zip(gaps, ds)])[0]
                for ds in itertools.product([-1, 1], repeat=4))
    isomer, ground = .00824, .00371
    nuclear = isomer-ground
    events, window = 49, 160
    prob_exit = -math.expm1(-isomer*170)
    competing = [prob_exit*nuclear/isomer, prob_exit*ground/isomer, 1-prob_exit]
    assert abs(sum(competing)-1) < 1e-12
    assert 213 < worst < 215
    return {
        'round':2241, 'species':'bare Ru-94, q=+44e',
        'ring_initial_observed_window_us_and_tagged_events':[20,180,49],
        'reanalysis_window_us_first_stage_candidates_final_candidates':[15,185,235,54],
        'final_candidate_fraction_given_first_stage_only':round(54/235, 8),
        'rounded_cascade_steps_keV':gaps, 'calibration_period_shift_ps':round(lap_ns*1000*sum(gaps)/mass/gamma**2, 5),
        'nominal_extreme_recoil_keV_c':[round(p_lo,5),round(p_hi,5)],
        'nominal_extreme_rest_frame_kinetic_energy_eV':[round(k_lo,6),round(k_hi,6)],
        'worst_minimum_keV_c_if_each_gap_is_within_one_keV':round(worst,5),
        'pair_example_intermediate_momentum_keV_c_and_pair_invariant_keV':[round(p2,6),round(pair_mass,6)],
        'bare_spin_zero_ground_internal_output_only_qubit_Bell_fraction':.25,
        'laboratory_survival_rates_inverse_us':[ground,isomer], 'radiative_rate_if_equal_nonradiative_loss':round(nuclear,8),
        'rest_half_life_us_if_equal_loss':round(math.log(2)/gamma/nuclear,4),
        'survival_statistics_alone_infinite_half_life_required_loss_ratio':round(isomer/ground,6),
        'conditional_fractions_after_entry_at_15us_decay_loss_remain_until_185us':[round(x,7) for x in competing],
        'retrospective_window_20_to_180_mean_relative_age_us_observed':70.3,
        'mean_and_SE_us_for_49_immediate_detection':conditional_age(isomer,window,events),
        'mean_and_SE_us_for_49_require_same_ion_to_end':conditional_age(nuclear,window,events)}


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=Path(__file__).with_name('independent_results.json')
    payload=(json.dumps(solve(),indent=2)+'\n').encode()
    if args.check:
        assert json.loads(result.read_bytes())==json.loads(payload)
    else:
        result.write_bytes(payload)
    print('2241 independent',hashlib.sha256(payload).hexdigest()[:12])
