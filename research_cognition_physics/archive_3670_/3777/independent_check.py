"""Heat delivered to each contact of a periodically driven one-level dot."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def steady_cycle(d, left, right, n):
    gamma = left + right
    omega = d["omega_over_tunnel_sum"] * d["tunnel_sum_s"]
    kT = d["kB_J_K"] * d["temperature_K"]
    phase = 2 * np.pi * np.arange(n) / n
    en = d["level_center_in_kT"] + d["level_modulation_in_kT"] * np.cos(phase)
    f = 1 / (1 + np.exp(en))
    fk = np.fft.rfft(f)
    harmonic = np.arange(len(fk))
    nk = fk * gamma / (gamma + 1j * omega * harmonic)
    occ = np.fft.irfft(nk, n=n)
    assert np.min(occ) > 0 and np.max(occ) < 1
    period = 2 * np.pi / omega
    work = -2 * np.pi * kT * d["level_modulation_in_kT"] * np.mean(occ * np.sin(phase))
    heats = []
    for rate in (left, right):
        into_dot = rate * ((1 - occ) * f - occ * (1 - f))
        assert abs(np.mean(into_dot) / rate) < 1.e-13
        heats.append(float(-period * kT * np.mean(en * into_dot)))
    assert math.isclose(work, sum(heats), rel_tol=1.e-11) and min(heats) > 0
    assert np.allclose(np.array(heats)/work, [left/gamma,right/gamma],rtol=1.e-11)
    response = nk[1] / fk[1]
    tan_lag = float(-response.imag / response.real)
    assert math.isclose(tan_lag,omega / gamma,rel_tol=1.e-13)
    return {"phase_tangent":tan_lag,"cycle_work_in_kT":float(work/kT),
            "contact_heat_aW":[v/period*1.e18 for v in heats],
            "contact_heat_per_cycle_in_kT":[v/kT for v in heats]}


def calculate(d):
    gamma = d["tunnel_sum_s"]
    factor = d["left_barrier_rate_multiplier"]
    h = d["phase_tangent_halfwidth"]
    nc = d["scan_samples"]
    results = []
    for eta in d["left_rate_fractions"]:
        left = eta * gamma
        right = gamma - left
        baseline = steady_cycle(d,left,right,nc)
        refined = steady_cycle(d,left,right,nc*d["sample_multiplier_for_convergence"])
        assert math.isclose(baseline["cycle_work_in_kT"],refined["cycle_work_in_kT"],rel_tol=1.e-13)
        touched = steady_cycle(d,factor*left,right,nc)
        r0 = baseline["phase_tangent"]
        r1 = touched["phase_tangent"]
        inferred = (1-r0/r1)/(1-factor)
        assert math.isclose(eta,inferred,rel_tol=1.e-12)
        band = [max(0.,(1-(r0+h)/(r1-h))/(1-factor)),min(1.,(1-(r0-h)/(r1+h))/(1-factor))]
        assert band[0] < eta < band[1]
        results.append({"left_rate_fraction":eta,
                        "dc_series_rate_Hz":left*right/gamma,
                        "initial":baseline,"lag_after_left_reduction":r1,
                        "left_heat_fraction_from_two_phase_readings":band})
    assert math.isclose(results[0]["dc_series_rate_Hz"],results[1]["dc_series_rate_Hz"])
    assert results[0]["left_heat_fraction_from_two_phase_readings"][0] > results[1]["left_heat_fraction_from_two_phase_readings"][1]
    return {"drive_frequency_MHz":d["omega_over_tunnel_sum"]*gamma/(2*math.pi*1.e6),
            "models":results}


def tidy(value):
    if isinstance(value,list):
        return [tidy(v) for v in value]
    if isinstance(value,dict):
        return {k:tidy(v) for k,v in value.items()}
    if isinstance(value,float):
        return float(format(value,".10g"))
    return value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=tidy(calculate(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))))
    target=HERE/"independent_results.json"
    if args.check:
        assert out==json.loads(target.read_text(encoding="utf8"))
        print("3777 independent periodic transport, two-contact heat, and phase checks passed")
    else:
        target.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
