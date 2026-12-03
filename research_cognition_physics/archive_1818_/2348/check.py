"""Double Pulsar source-tag beat and the orbital-work degeneracy, in SI."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def calculate():
    x = json.loads((HERE / 'inputs.json').read_text(encoding='utf-8'))
    c, ecc = x['c_m_per_s'], x['eccentricity']
    epoch = x['observation_epoch_mjd']
    spin = np.array(x['spin_period_ms']) / 1000
    pdot = np.array(x['period_derivatives'])
    spin += pdot * (epoch - x['reference_epoch_mjd']) * 86400
    pa, pb = spin
    ratio = pb / pa
    orbit = x['orbital_period_days'] * 86400
    n = 2 * math.pi / orbit
    omega_b = (x['periastron_A_reference_deg'] + 180
               + x['periastron_advance_deg_per_year'] * (epoch-x['periastron_epoch_mjd']) / 365.25)
    ax, bx = x['x_A_B_light_seconds']
    sini = x['timing_sin_inclination']
    a_c = (ax + bx) / sini
    beta = n * a_c

    def geometry(longitude):
        theta = np.deg2rad(np.asarray(longitude) - omega_b)
        radial = a_c * (1 - ecc**2) / (1 + ecc*np.cos(theta))
        velocity = beta * ecc * np.sin(theta) / np.sqrt(1-ecc**2)
        angular_rate = n * (1+ecc*np.cos(theta))**2 / (1-ecc**2)**1.5
        return radial, velocity, angular_rate

    def beat(longitude, sense=0, speed_in_c=1):
        _, velocity, angular_rate = geometry(longitude)
        advance = ratio * (1 - velocity / speed_in_c) - sense * pb * angular_rate / (2*np.pi)
        return advance - np.rint(advance)

    def printed(z):
        return np.asarray(z, dtype=float).round(10).tolist()

    bright = np.asarray(x['first_bright_longitudes_deg'])
    r, dr, theta_dot = geometry(bright)
    interval = np.linspace(bright[0], bright[1], 4001)
    r_grid, _, q_dot = geometry(interval)
    dtheta = np.deg2rad(interval[1] - interval[0])
    duration = np.sum((1/q_dot[1:] + 1/q_dot[:-1]) * .5) * dtheta
    integral = np.sum((beat(interval[1:]) / q_dot[1:]
                       + beat(interval[:-1]) / q_dot[:-1]) / 2) * dtheta / pb
    exact = ((ratio-round(ratio))*duration/pb - (r_grid[-1]-r_grid[0])/pa)
    assert abs(exact-integral) < 1e-6
    span = (bright[1] - bright[0]) / 360
    # Compare two phase models after one unknown constant phase is aligned.
    phase_difference = ((r_grid - r_grid[0]) / pa - (interval-interval[0])/360)
    alternative_offset = (-(r_grid-r_grid[0]) / pa + (interval-interval[0])/360)
    assert np.max(np.abs(phase_difference + alternative_offset)) < 1e-12
    eta = 2*n*ax / (3*sini)
    assert np.isclose(eta, 2/3 * ax/(ax+bx) * beta)
    nominal_luminosity = 4*np.pi**2 * x['conditional_I_kg_m2'] * pdot[0] / pa**3
    return {
        'B_periastron_observation_deg': printed(omega_b),
        'spin_ratio_and_geometric_central_alias': printed([ratio,ratio-round(ratio)]),
        'relative_orbit_light_seconds_and_betaK': printed([a_c,beta]),
        'bright1_center_separations_light_seconds': printed(r),
        'bright1_relative_radial_speed_over_c': printed(dr),
        'bright1_c_propagation_alias_at_endpoints_zero_sense': printed(beat(bright)),
        'bright1_c_propagation_alias_at_endpoints_prograde': printed(beat(bright,1)),
        'bright1_c_propagation_alias_at_endpoints_retrograde': printed(beat(bright,-1)),
        'bright2_c_propagation_alias_at_endpoints_zero_sense': printed(beat(x['second_bright_longitudes_deg'])),
        'bright1_half_light_speed_alias_zero_sense': printed(beat(bright,0,.5)),
        'prospective_first_bright_sampling_duration_s': printed(duration),
        'within_pulse_predicted_milliseconds': printed(1000*pa/(1-dr)),
        'printed_peak_interval_and_fft_bin': printed([.196-.002,.196+.005,1/x['overlapping_segment_B_turns']]),
        'prograde_to_zero_local_delay_change_ms': printed(1000*pa*span),
        'prograde_to_retro_local_delay_change_ms': printed(2000*pa*span),
        'c_to_c_half_local_delay_change_ms_at_fixed_sense': printed(1000*abs(r[1]-r[0])),
        'light_time_sweep_in_A_turns': printed((r[1]-r[0])/pa),
        'spin_modulated_half_period_ms': printed(500*pa),
        'conditional_spin_power_W_for_fiducial_I': round(nominal_luminosity, -13),
        'conditional_equivalent_mass_loss_kg_per_s': round(nominal_luminosity / c**2, 2),
        'dimensionless_work_fraction_matching_isotropic_mass_loss': printed(eta),
        'relative_orbit_speed_m_per_s': printed(beta*c)
    }


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--check', action='store_true')
    raw = (json.dumps(calculate(), indent=2) + '\n').encode()
    out = HERE / 'results.json'
    if cli.parse_args().check:
        assert raw == out.read_bytes()
    else:
        with out.open('xb') as handle:
            handle.write(raw)
    print('2348', hashlib.sha256(raw).hexdigest()[:12])
