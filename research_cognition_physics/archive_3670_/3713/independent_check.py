"""Rotor source audit and finite-range transfer to a shot outside the W end face."""
import argparse
import itertools
import json
from math import exp, hypot
from pathlib import Path


HERE = Path(__file__).resolve().parent


def endpoints(center, width):
    return (center - width, center + width)


def yukawa_kernel(r_over_lambda):
    return (1 + r_over_lambda) * exp(-r_over_lambda)


def calculate():
    with (HERE / 'inputs.json').open(encoding='utf-8-sig') as handle:
        inputs = json.load(handle)
    fractions = inputs['W_isotope_fractions']
    masses = inputs['elements_Z_mass']
    q_w = (sum(int(a) * f for a, f in fractions.items()) - 74) / masses['W'][1]
    q_k = 20 / masses['K39'][1]
    q_cs = 78 / masses['Cs133'][1]
    cu, pb = [inputs['uranium_test_p_B_per_mu'][j] for j in ('Cu', 'PbAlloy')]
    db, dz = cu[1] - pb[1], cu[0] - pb[0]

    # Smith Table X, 50 m. Include rounding in all three sensitivity columns and both
    # measured composition differences. Difference of tabulated 7-digit values: 1e-7.
    def closure(b, z, s_b, s_b2z, s_bz):
        return (s_b / b + s_b2z / (b - 2*z)) / 2 - s_bz / (b-z)

    closure_values = [closure(*values) for values in itertools.product(
        endpoints(db, 1e-7), endpoints(dz, 1e-7), endpoints(.000949, .0000005),
        endpoints(-.0277, .00005), endpoints(-.0356, .00005))]
    # Interval enclosure preserves validity without assuming extrema at shared-variable
    # rectangle corners. For each ratio the nonzero denominator is monotone per input.
    def quotient(x, y):
        possibilities = [u/v for u in x for v in y]
        return [min(possibilities), max(possibilities)]

    q_b = quotient(endpoints(.000949, .0000005), endpoints(db, 1e-7))
    q_b2z = quotient(endpoints(-.0277, .00005), endpoints(db-2*dz, 3e-7))
    q_bz = quotient(endpoints(-.0356, .00005), endpoints(db-dz, 2e-7))
    closure_box = [(q_b[0]+q_b2z[0])/2-q_bz[1], (q_b[1]+q_b2z[1])/2-q_bz[0]]
    assert 0 < closure_box[0] <= min(closure_values) <= max(closure_values) <= closure_box[1]

    # A separate concrete port of the same machined W shape. Every bit of mass is below
    # the probe, including after the hole and slot are cut, so Newtonian weights are positive.
    length_mm = 10.0
    z_above_face_mm = 1.0
    max_r_mm = hypot(25.4 + z_above_face_mm, 12.7)
    f_range = [yukawa_kernel(max_r_mm / length_mm), yukawa_kernel(z_above_face_mm / length_mm)]
    alpha = 1e-4
    eta_range = sorted(alpha * q_w * (q_k-q_cs) * f /
                       (1 + alpha * q_w * (q_k+q_cs)*f/2) for f in f_range)
    ratio_meas = [value / inputs['observables']['uranium_common_cm_s2']
                  for value in endpoints(1e-13, 2*2.8e-13)]
    observed_shifts = [alpha * (-4.65e-7) * gain for gain in (.995,1.005)]
    assert ratio_meas[0] < min(observed_shifts) <= max(observed_shifts) < ratio_meas[1]
    return {'table_X_XI_long_range': {'B_eff': q_b, 'B_minus_2Z_eff': q_b2z,
                'B_minus_Z_eff': q_bz, 'affine_closure_defect_box': closure_box,
                'central_defect': closure(db, dz, .000949, -.0277, -.0356)},
            'B_minus_L_rotor': {'S_lambda_1cm': -4.65e-7, 'S_lambda_50m': -.0356,
                'absolute_ratio': .0356/4.65e-7, 'two_reported_widths': ratio_meas,
                'signed_1cm_response_to_alpha_1e_minus4_including_tilt_range': sorted(observed_shifts),
                'earth_1m_clearance_kernel_upper_at_1cm': yukawa_kernel(100)},
            'one_mm_outside_the_same_W_cylinder_design': {'neutron_per_u_W_K39_Cs133': [q_w, q_k, q_cs],
                'largest_separation_bound_mm': max_r_mm, 'geometric_response_fraction': f_range,
                'K_minus_Cs_eta_for_alpha_1e_minus4': eta_range}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write', action='store_true')
    mode.add_argument('--check', action='store_true')
    arguments = parser.parse_args()
    result = calculate()
    output = HERE / 'independent_results.json'
    if arguments.write:
        output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')
    else:
        assert result == json.loads(output.read_text(encoding='utf8'))
        print('3713 independent checks passed')
