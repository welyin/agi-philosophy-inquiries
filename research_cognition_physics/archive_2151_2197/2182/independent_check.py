"""Same-bin optical pilot, blind rotor command and all scheduled preparations."""
import argparse
import cmath
from fractions import Fraction as F
import hashlib
import json
from math import asin, comb, cos, degrees, pi, sin
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUADS = (1, 1j, -1, -1j)


def four_powers(rotor, optical, gain):
    return [abs(gain*(rotor + optical*j))**2 for j in QUADS]


def phasor(power):
    i0, i1, i2, i3 = power
    return 2*complex(i0-i2, i1-i3)/sum(power)


def sinc_pi(turns):
    return 1 if not turns else sin(pi*float(turns))/(pi*float(turns))


def binom_tail(n, k, p):
    return sum(comb(n, j)*p**j*(1-p)**(n-j) for j in range(k, n+1))


def run():
    # Jones et al., arXiv:2609.01917v1 Table 1 row 1 (3f), GPS seconds.
    rotor = F("34.9432")
    pcal = F("35.1000")
    T = 1283184018 - 1283182218
    beat = pcal-rotor
    turns = T*beat
    matched_width = F("0.00005")
    guarded_visibility = sinc_pi(T*matched_width)
    # Prospective bound uses a separately guaranteed mismatch, not an error bar.
    min_r, max_r = F(1, 2), F(2)
    v_min = min(2*r/(1+r*r) for r in (min_r, max_r))
    disk_radius = .1
    axis_error = degrees(asin(disk_radius/(float(v_min)*guarded_visibility)))
    ang_margin = 90-30-2*axis_error
    assert ang_margin > 40

    n_force = cmath.rect(1.2, .71)
    light = cmath.rect(.84, -.19)
    anchor = phasor(four_powers(n_force, light, 1))
    for sign, gain in ((1, cmath.rect(.34, 1.1)), (-1, cmath.rect(2.7, -2))):
        actual_power = four_powers(sign*n_force, light, gain)
        head_only = four_powers(n_force, light, sign*gain)
        pilot_spoof = four_powers(n_force, sign*light, gain)
        assert abs(phasor(actual_power)-sign*anchor) < 1e-14
        assert abs(phasor(head_only)-anchor) < 1e-14
        assert max(abs(a-b) for a,b in zip(actual_power,pilot_spoof)) < 1e-13

    p_hot, w = F(1, 4), F(1, 2)
    available = 2*p_hot*w*(1-w)
    fresh_pair = 2*p_hot*w*(1-p_hot*w)
    full_null = available/2
    n, k = 256, 27
    return {
        "published_other_study_table1_row1":{
            "NCal_3f_hz":float(rotor), "Y_PCal_hz":float(pcal),
            "duration_seconds":T, "difference_hz":float(beat),
            "relative_cycles":float(turns),
            "rectangular_unit_cross_term_modulus_at_printed_frequencies":
                round(abs(sinc_pi(turns)), 12),
            "unit_envelope_at_printed_frequencies":round(1/(pi*float(turns)), 12)},
        "registered_future_example":{
            "worst_relative_frequency_mismatch_hz":float(matched_width),
            "min_rectangular_visibility":round(guarded_visibility, 12),
            "DC_visibility_min_from_ratio_one_half_to_two":str(v_min),
            "max_angle_error_each_axis_deg":round(axis_error, 10),
            "margin_before_90deg_with_30deg_differential_drift":round(ang_margin, 10),
            "common_readout_flips_relative_phase":False,
            "sign_given_to_optical_source_instead_identical_powers":True},
        "source_and_all_scheduled_scores":{
            "two_records_unequal_reused_hot_bit":str(available),
            "two_records_unequal_independent_bits":str(fresh_pair),
            "full_correct_upper_blind":str(full_null), "full_correct_ideal":str(available),
            "example_trials":n, "example_min_correct":k,
            "binomial_tail_bound_if_conditional_blind_null":
                round(float(binom_tail(n,k,full_null)),12),
            "power_for_iid_ideal_candidates":
                round(float(binom_tail(n,k,available)),12)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(run(), indent=2, sort_keys=True)+"\n").encode()
    path = HERE / "independent_results.json"
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("stored 2182 independent results differ")
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
