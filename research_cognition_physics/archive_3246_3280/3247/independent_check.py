"""Exact ray maps with two causal onboard buffers; units are seconds."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PERIOD = 8*86400.
SIGNAL = 5.e-10
FRACTION = 1.e-4
K = 2*math.pi/PERIOD
AMP = SIGNAL*FRACTION/K
BASE_BUFFER = 20.e-9


def d(t):
    return AMP*np.sin(K*t)


def dinverse(t):
    # g^-1(t)=t+u. Compute only u so nanosecond changes survive an eight-day grid.
    u=-d(t)
    for _ in range(3):
        u = -AMP*(np.sin(K*t)*np.cos(K*u)+np.cos(K*t)*np.sin(K*u))
    return u


def calculate():
    ts = np.linspace(0,PERIOD,4097)
    ds=d(ts)
    # U_B, D_B carry opposite relabelings, with clear physical delays in each box.
    # Put the argument of g^-1 at t+ds and retain the small shift analytically.
    phase=K*ts
    sin_g=np.sin(phase)*np.cos(K*ds)+np.cos(phase)*np.sin(K*ds)
    cos_g=np.cos(phase)*np.cos(K*ds)-np.sin(phase)*np.sin(K*ds)
    inv=-AMP*sin_g
    for _ in range(3):
        inv=-AMP*(sin_g*np.cos(K*inv)+cos_g*np.sin(K*inv))
    residue=np.max(np.abs(ds+inv))
    assert residue < 2e-22
    tx_delay=BASE_BUFFER+dinverse(ts)
    rx_delay=BASE_BUFFER+ds
    assert min(tx_delay.min(),rx_delay.min())>0 and AMP*K<1
    # Observables: extra round-trip delay rate, single downlink frequency fraction,
    # and local measurement of TX delay rate. Columns: RX, TX, true clock offset rate.
    measured=np.array([[1.,1.,0.],[0.,-1.,1.]])
    local=np.vstack((measured,[0.,1.,0.]))
    assert np.allclose(measured@np.array([1.,-1.,-1.]),0)
    frequency_GHz=[8.4,15.]
    return {"design":{"period_days":PERIOD/86400,"test_redshift_amplitude":SIGNAL,
                      "test_fraction":FRACTION,"hardware_delay_amplitude_ns":1e9*AMP,
                      "onboard_each_buffer_base_ns":1e9*BASE_BUFFER},
            "positive_delay_interval_ns":[1e9*(BASE_BUFFER-AMP),1e9*(BASE_BUFFER+AMP)],
            "round_trip_composition_absolute_residual_sec_less_than":2e-22,
            "one_way_fractional_angular_frequency_amplitude":AMP*K,
            "carrier_hz_change_at_unit_external_Doppler":[g*1e9*AMP*K for g in frequency_GHz],
            "full_phase_excursion_amplitude_cycles":[g*1e9*AMP for g in frequency_GHz],
            "measurement_rank_without_and_with_independent_tx_calibration":[
                int(np.linalg.matrix_rank(measured)),int(np.linalg.matrix_rank(local))],
            "coherent_link_null_direction":[1,-1,-1],
            "amplitude_ns_for_tenth_of_test_fraction":AMP*1e8,
            "lab_common_clock_73km_calibration_uncertainty_ps_as_reported":74}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    return float(f"{x:.12g}") if isinstance(x,(float,np.floating)) else x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(calculate())
    dest=HERE/"independent_results.json"
    if args.check:
        assert result==json.loads(dest.read_text(encoding="utf-8"))
        print("3247 independent verified")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
