"""Magnetometry, two-body scattering and finite-pulse imaging in 6Li-53Cr."""
import argparse
import json
import math
from pathlib import Path


def run():
    h = 6.62607015e-34
    hbar = h/(2*math.pi)
    mu_b = 9.2740100657e-24
    dm = 2*mu_b
    a0 = 5.29177210544e-11
    u = 1.66053906892e-27
    m1, m2 = 6.0151229*u, 52.9406482*u
    mass = m1*m2/(m1+m2)
    detuning = .004e-4
    abg, width = 41.5*a0, .47e-4
    r_old = hbar**2/(2*mass*abg*width*dm)
    open_old = 1/math.sqrt(1+4*r_old*detuning/(abg*width))
    def inferred(moment, d):
        opened = (moment-5)/2
        return hbar*math.sqrt((1/opened**2-1)/(8*mass*dm*d))/a0
    opened = (5.85-5)/2
    bound_khz = dm*detuning/h*(1-opened)/(1+opened)/1000
    od = {}
    for duration, intensity in [(11., .20),(40., .24)]:
        saturation = intensity/2.54
        linear_rate = math.pi*5.87e6*saturation
        def apparent(rate):
            x = rate*opened*duration*1e-6
            return 1+math.expm1(-x)/x
        od[str(duration)] = {"low_s_approx":apparent(linear_rate),
                             "two_level_saturation":apparent(linear_rate/(1+saturation))}
    return {"earlier_collision_model_Rstar_a0":r_old/a0,
            "earlier_collision_model_mu_at_4mG_in_muB":5+2*open_old,
            "earlier_model_mu_if_detuning_1_and_7_mG":
                [5+2/math.sqrt(1+4*r_old*d*1e-7/(abg*width)) for d in [1.,7.]],
            "SG_open_fraction":opened, "SG_closed_fraction":1-opened,
            "SG_binding_slope_kHz_per_mG":dm*(1-opened)*1e-7/h/1000,
            "SG_inferred_Rstar_a0":inferred(5.85,detuning),
            "SG_Rstar_range_moment_only":[inferred(5.90,detuning),inferred(5.80,detuning)],
            "SG_binding_kHz_with_isolated_pole":bound_khz,
            "Li_image_fraction_low_OD_near_resonance":od}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return float(format(x,".9g"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    data = rounded(run())
    f = Path(__file__).with_name("independent_results.json")
    if p.parse_args().check:
        assert json.loads(f.read_text(encoding="utf-8")) == data
        print("3137 independent OK")
    else:
        f.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
