"""Area of the measured arm separation, diamond differences and detuning controls."""
import argparse
import json
from math import pi
from pathlib import Path


def integrate(accel, pulse, delay, half_time):
    hold = half_time-delay
    stages = [(pulse,accel*hold/pulse), (delay,0), (2*hold,-accel),
              (delay,0), (pulse,accel*hold/pulse)]
    z=v=area=0.
    for t, f in stages:
        area += z*t + v*t*t/2 + f*t**3/6
        z += v*t + f*t*t/2
        v += f*t
    assert abs(z)<1e-14 and abs(v)<1e-14
    return area


def run():
    rb, hbar = 1.4431606e-25,6.62607015e-34/(2*pi)
    da,dg=.991,.2
    pulse, delay, half_time=80e-6,77e-6,1200e-6
    total=2*(half_time+pulse)
    g=9.91
    areas=[integrate(g+s*da, pulse,delay,half_time) for s in (-1,1)]
    half=(areas[1]-areas[0])/2
    cross=-rb*dg*half/hbar
    # Intentionally arbitrary additive phases for each independent control.
    f_a={-1:1.4,1:-3.8}
    f_g={-1:-2.2,1:4.1}
    phases={(s,t): f_a[s]+f_g[t]-rb/hbar*t*dg*areas[(s+1)//2]
            for s in (-1,1) for t in (-1,1)}
    assert abs(sum(s*t*x for (s,t),x in phases.items())/4-cross)<1e-13
    hold_time=2*(half_time-delay)
    return {
        "half_time_us": 1200, "magnetic_offset_each_m_s2":da,"platform_acceleration_each_m_s2":dg,
        "integrated_arm_area_low_high_um_ms":[round(a*1e9,9) for a in areas],
        "magnetic_half_difference_um_ms":round(half*1e9,9),
        "quarter_alternating_phase_rad":round(cross,9),
        "total_signed_four_run_combination_rad":round(4*cross,9),
        "one_stage_excursion_from_rest_um":round(dg*total**2/2*1e6,9),
        "hold_only_detuning_Hz_for_main_even_0p85536_rad":round(.85536/(2*pi*hold_time),9),
        "mixed_detuning_Hz_for_0p02_rad_budget":round(.02/(2*pi*hold_time),9),
    }


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=Path(__file__).with_name("independent_results.json")
    result=run()
    if args.check:
        if result!=json.loads(out.read_text(encoding="utf-8")):
            raise SystemExit("3156 independent result mismatch")
        print("3156 independent OK")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
