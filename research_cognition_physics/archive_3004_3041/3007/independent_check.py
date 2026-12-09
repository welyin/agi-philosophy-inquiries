"""Audit the simultaneous Tokyo baseline and the Kepler modulation in Galileo clock time."""
import argparse
import json
from math import hypot, pi, sqrt
from pathlib import Path

import numpy as np


C_LIGHT = 299792458.0
ALPHA = 0.19e-5
SIGMA_ALPHA = 2.48e-5


def orbit():
    gm = 3.986004418e14
    period = 13 * 3600.0  # representative stated period; not a fitted ephemeris
    ecc = 0.162
    motion = 2*pi/period
    axis = (gm/motion**2)**(1/3)
    mean = 2*pi*np.arange(32768)/32768
    anomaly = mean.copy()
    for _ in range(7):
        anomaly -= (anomaly - ecc*np.sin(anomaly) - mean)/(1-ecc*np.cos(anomaly))
    r = axis*(1-ecc*np.cos(anomaly))
    speed2 = gm*(2/r-1/axis)
    gravity_rate = -gm/r/C_LIGHT**2
    clock_rate = gravity_rate - speed2/(2*C_LIGHT**2)
    scale = ecc*sqrt(gm*axis)/C_LIGHT**2
    profile = np.sin(anomaly)
    fourier = [float(2*np.mean(profile*np.sin(k*mean))) for k in (1, 2, 3)]
    # Integrate each rate numerically in actual mean time, project on the clock harmonics.
    rates = []
    for k, coef in enumerate(fourier, 1):
        derivatives = [2*np.mean(y*np.cos(k*mean))/(k*motion) for y in (gravity_rate,clock_rate)]
        np.testing.assert_allclose(derivatives, [-scale*coef,-2*scale*coef],rtol=4e-12)
        rates.append([float(v*1e9) for v in derivatives])
    return {"rounded_input_period_hours":13,"eccentricity":ecc,"semimajor_axis_m":axis,
            "perigee_to_apogee_km":2*axis*ecc/1e3,"sinE_sine_coefficients":fourier,
            "second_to_first":fourier[1]/fourier[0],"signed_phase_amplitudes_ns_gravity_and_total":rates,
            "gravity_anomaly_at_one_published_sigma_ps":
                [1000*abs(row[0])*SIGMA_ALPHA for row in rates]}


def tokyo():
    h0, h_now, sigma_h = 452.632, 452.596, 0.013
    gravity, sigma_g = 9.797248, 0.000024
    scale = 1e18/C_LIGHT**2
    local = scale*gravity*h_now
    sigma_local = scale*hypot(gravity*sigma_h, h_now*sigma_g)
    modeled = 49337.1*(1+ALPHA)
    sigma = hypot(49337.1*SIGMA_ALPHA, 1.4*(1+ALPHA))
    assert abs(local-49337.1)<0.12 and abs(sigma_local-1.4)<0.05
    return {"simultaneous_gravimetric_SI":gravity*h_now,
            "from_rounded_raw_height_and_g_in_1e18":local,
            "sigma_if_independent_h_g":sigma_local,"published_Galileo_transferred_to_Tokyo":modeled,
            "published_cross_prediction_sigma":sigma,"clock_minus_prediction":49337.8-modeled,
            "combined_sigma_assuming_independent_published_totals":hypot(4.3,sigma),
            "early_laser_epoch_bias_in_1e18":(h0-h_now)*gravity*scale*(1+ALPHA),
            "one_width_limit_if_height_errors_anticorrelated_in_1e18":2*sigma_h*gravity*scale}


def verify(current, saved):
    if isinstance(current,dict):
        assert current.keys()==saved.keys()
        for key in current:
            verify(current[key],saved[key])
    else:
        np.testing.assert_allclose(current,saved,rtol=2e-12,atol=2e-11)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    action=cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--write",action="store_true")
    action.add_argument("--check",action="store_true")
    args=cli.parse_args()
    data={"Tokyo":tokyo(),"Galileo_representative_profile":orbit()}
    target=Path(__file__).with_name("independent_results.json")
    if args.write:
        with target.open("x",encoding="utf-8") as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        verify(data,json.loads(target.read_text(encoding="utf-8")))
        print("3007 independent: Tokyo baseline, orbital phase and two harmonic residuals verified")
