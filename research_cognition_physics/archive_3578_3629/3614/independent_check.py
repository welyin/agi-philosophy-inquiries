import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "independent_results.json"

def compute(cfg):
    a=cfg["icon"]; b=cfg["hou"]; c=cfg["c_m_s"]
    uncertainty=[a["riken_clock_potential_m2_s2"][1],a["ptbt_clock_potential_m2_s2"][1]]
    pot=[a["riken_clock_potential_m2_s2"][0],a["ptbt_clock_potential_m2_s2"][0]]
    combined=np.average(pot,weights=1/np.square(uncertainty))
    scale=combined/a["geodetic_potential_m2_s2"][0]
    signal=scale*b["m2_model_fractional_peak"]
    omega=2*np.pi*b["m2_scan_frequency_uHz"]*1e-6
    spin=7.292115e-5
    L=b["fiber_km"]*1000
    delay=2*signal/omega
    area=c**2*delay/(4*spin)
    spatial=area/L
    any_motion=c**2*delay/(2*L*(2*spin+omega))
    return dict(delay_amplitude_fs=1e15*delay,projected_area_km2=area/1e6,
                minimum_moving_path_amplitude_if_rotation_only_m=spatial,
                minimum_motion_amplitude_including_medium_velocity_m=any_motion,
                possible_fraction_at_assumed_10cm=.1/any_motion)


def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
