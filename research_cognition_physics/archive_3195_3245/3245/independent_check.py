"""Finite-frequency source and contact with all sideband energy and occupation flows."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
H = 6.62607015e-34
E = 1.602176634e-19
KB = 1.380649e-23


def sidebands(q, amplitude, samples=4096):
    theta = 2*np.pi*np.arange(samples)/samples
    phase = np.exp(1j*(q*theta+amplitude*np.sin(theta)))
    coeff = np.fft.fft(phase)/samples
    orders = np.arange(-30,31)
    probs = np.abs(coeff[orders % samples])**2
    assert abs(probs.sum()-1)<1e-14
    return orders,probs


def thermal_voltage(x, reduced_T):
    return x/math.tanh(x/(2*reduced_T)) if x else 2*reduced_T


def calculate(q, a, f_ghz, resistance=70., temperature_K=.027):
    k,p=sidebands(q,a)
    excess_e=np.maximum(k,0)@p
    holes=np.maximum(-k,0)@p
    moment2=k**2@p
    assert np.isclose(excess_e-holes,q) and np.isclose(moment2,q*q+a*a/2)
    kr,pr=sidebands(-q,-a)
    assert np.allclose(p,pr[::-1])
    freq=f_ghz*1e9
    voltage=H*freq/E
    reduced_T=KB*temperature_K/(H*freq)
    excess_noise=sum(pk*thermal_voltage(order,reduced_T) for order,pk in zip(k,p))-thermal_voltage(q,reduced_T)
    power=voltage**2*moment2/resistance
    theta=2*np.pi*np.arange(32768)/32768
    adiabatic_abs=float(np.mean(abs(q+a*np.cos(theta))))
    return {"dc_quanta":q,"ac_quanta":a,"frequency_ghz":f_ghz,
            "voltage_unit_microvolt":voltage*1e6,"electron_temperature_over_hf":reduced_T,
            "right_electrons_and_holes_per_transmission_zero_T":[excess_e,holes],
            "forward_minus_reverse_net_quanta_per_transmission":2*q,
            "total_heat_in_hf_per_transmission":moment2,
            "heat_per_reservoir_in_hf_per_transmission":moment2/2,
            "junction_mean_current_nA":q*voltage/resistance*1e9,
            "junction_drive_work_rate_pW":power*1e12,
            "junction_ac_part_pW":voltage**2*a*a/(2*resistance)*1e12,
            "zero_T_noise_extra_above_dc_in_partition_units":excess_e+holes-abs(q),
            "zero_T_time_averaged_static_extra_noise":adiabatic_abs-abs(q),
            "finite_T_excess_above_dc_in_tunnel_units":excess_noise,
            "finite_T_excess_noise_temperature_mK":excess_noise*H*freq/(2*KB)*1e3}


def run():
    out={}
    for freq, actual_a in ((10.,1.075),(20.,1.055)):
        out[str(freq)]={
            "zero_mean_ac":calculate(0,1,freq),
            "ac_equals_dc":calculate(1,1,freq),
            "reported_alternative_ac_calibration_at_dc_one":calculate(1,actual_a,freq)}
    return out


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        if abs(x)<1e-13:
            return 0.
        return float(f"{x:.11g}")
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    obj=clean(run())
    dest=HERE/"independent_results.json"
    if args.check:
        assert obj==json.loads(dest.read_text(encoding="utf-8"))
        print("3245 independent verified")
    else:
        dest.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")
