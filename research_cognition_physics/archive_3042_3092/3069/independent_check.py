"""Swapped calibration, closed elastic interface and a retarded transmission port."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run():
    # Positive finite bars; kg/s, m/s, m. Read after wave arrivals and before the first end echo.
    z0, a, b = 100., 2., 0.5
    zl, zr = z0*a, z0*b
    vl, vr = 0.1, -0.1
    common_v = (zl*vl + zr*vr)/(zl+zr)
    left = zl*(vl-common_v)
    right = zr*(common_v-vr)
    assert math.isclose(left, right)
    force_unit = z0*(vl-vr)/2
    f = left/force_unit
    collision = dict(left_velocity_m_s=vl, right_velocity_m_s=vr, common_velocity_m_s=common_v,
                     impedance_left_right_kg_s=[zl,zr], left_force_N=left, right_force_N=right,
                     normalized_force=f, square_root_comparison=math.sqrt(a*b),
                     swapped_composition_ratio=f*f/(a*b),
                     impulse_each_magnitude_Ns=left*20e-6,
                     gauges_first_arrival_us=[1e6*.02/2000,1e6*.01/1000],
                     first_free_end_echo_at_gauges_us=[1e6*(2*.20-.02)/2000,1e6*(2*.15-.01)/1000])
    error_budget = [0.01,0.02,0.01]
    gain_radius = sum(error_budget)/2
    eta, base, delay = math.log(1.5), 0.5, 10e-9
    rows = []
    for f_hz in (5e6, 50e6):
        exponent = eta*abs(math.sin(math.pi*f_hz*delay))
        extrema = [base*math.exp(-exponent), base*math.exp(exponent)]
        samples = []
        for j in range(4096):
            phi = math.tau*j/4096
            earlier = base*math.exp(eta*math.cos(phi-math.tau*f_hz*delay))
            now = base*math.exp(-eta*math.cos(phi))
            samples.append(math.sqrt(earlier*now))
        assert max(abs(min(samples)-extrema[0]),abs(max(samples)-extrema[1])) < 2e-7
        rows.append(dict(frequency_Hz=f_hz, amplitude_extrema=extrema,
                         power_extrema=[v*v for v in extrema]))
    return dict(swap_test_log_error_budget=error_budget,
                admitted_factor_over_sqrt=[math.exp(-gain_radius),math.exp(gain_radius)],
                bipolar_bar_contact=collision,
                optical_model_delay_ns=delay*1e9, simultaneous_amplitude=base,
                retarded_test=rows)


def agree(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(agree(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(agree(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-15)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run()
    if parser.parse_args().check:
        assert agree(result,json.loads((HERE/"independent_results.json").read_text(encoding="utf8")))
        print("3069 swapped-calibration, reciprocal free rods and retarded-gain checks passed")
    else:
        print(json.dumps(result, indent=2))
