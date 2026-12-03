"""Swap the two physical frequencies of a calibrated, linearly driven rotor."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def response(drive_hz, shaft_hz, alpha, calibration=1.):
    # alpha uses frequency in Hz; angular momentum is converted separately.
    omega = 2 * math.pi * drive_hz
    rotation = 2 * math.pi * shaft_hz
    co = calibration * drive_hz * alpha(drive_hz-shaft_hz) / 2
    counter = calibration * drive_hz * alpha(drive_hz+shaft_hz) / 2
    torque = (co-counter) / omega
    heat = co * (1-rotation/omega) + counter * (1+rotation/omega)
    assert abs(co+counter-heat-rotation*torque) < 2e-12
    return np.array([co+counter, torque, heat])


def sig(x):
    return round(float(x), 12)


def compute():
    lo, hi = 277., 335.
    gain = lambda f: f/(60**2+f**2)    # design example in ohm/Hz, not fitted
    a = response(lo,hi,gain)
    b = response(hi,lo,gain)
    assert a[0]<0 and b[1]>0 and a[1]<0
    rest = [response(f,0.,gain)[0] for f in [hi-lo,hi+lo]]
    assert abs(sum(rest)/2-a[2]) < 2e-15
    # Real stationary response frequencies of the published circuit. Examine
    # every possible exchange and unequal independently measured coil factors.
    freqs = [107.,175.,277.,335.]
    for i,left in enumerate(freqs):
        for right in freqs[i+1:]:
            for kappa in [.86,1.,1.19]:
                for relax in [23.,60.,160.,500.]:
                    fn = lambda f: f/(f*f+relax*relax)
                    x = response(left,right,fn)
                    y = response(right,left,fn,kappa)/kappa
                    assert y[0]/right >= abs(x[0])/left-1e-15
                    assert abs(x[2]-y[2])<1e-15
                    assert abs(x[2]-x[0]-y[0])<1e-15
                    assert abs(x[1]+y[0]/(2*math.pi*right))<1e-15
                    assert abs(y[1]+x[0]/(2*math.pi*left))<1e-15
    # A same-body axial response absorbs power but carries zero axial torque.
    axial_a, axial_b = .13,.19
    mixed_a = a + [axial_a,0.,axial_a]
    mixed_b = b + [axial_b,0.,axial_b]
    guessed = mixed_a[0]+mixed_b[0]
    assert abs(guessed-mixed_a[2]-axial_b)<1e-14
    assert abs(guessed-mixed_b[2]-axial_a)<1e-14
    return {"round":2466,"independent":True,"published_resonance_Hz":freqs,
            "proposed_frequency_pair_Hz":[lo,hi],"rest_sidebands_Hz":[hi-lo,hi+lo],
            "observational_input_limits":"No matched resistance numbers used; Fig. 2 caption reports 6 and 75 standard deviations at 107 and 335 Hz separately.",
            "required_R_B_over_abs_R_A_if_beta_equal":sig(hi/lo),
            "lower_heat_per_extracted_watt_in_A":sig(hi/lo-1),
            "B_torque_per_Ampere_squared_per_negative_ohm_in_A_Nm":sig(1/(2*math.pi*lo)),
            "illustration_not_data":{"relaxation_Hz":60.,"stationary_R_asymptote_ohm":1.,
              "stationary_R_at_sidebands_ohm":list(map(sig,rest)),
              "A_R_ohm_torque_Nm_per_A2_heat_W_per_A2":list(map(sig,a)),
              "B_R_ohm_torque_Nm_per_A2_heat_W_per_A2":list(map(sig,b)),
              "hidden_axial_heating_per_A2_at_A_B": [axial_a,axial_b],
              "heat_prediction_overstates_actual_by_A_B": [axial_b,axial_a]}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    checking = parser.parse_args().check
    data=(json.dumps(compute(),ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
    target=HERE/'independent_results.json'
    if checking or target.exists():
        assert target.read_bytes()==data
    else:
        with target.open('xb') as out:
            out.write(data)
    print('2466 independent',hashlib.sha256(data).hexdigest()[:12])
