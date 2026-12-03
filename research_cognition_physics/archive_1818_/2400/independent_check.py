"""已发表的两台相机、双频和独立位置/电流校准。--check 核验冻结结果。"""
import argparse
import hashlib
import json
import math
from pathlib import Path


def sinc(x):
    return math.sin(x)/x if x else 1.


def width_bound(frequency, witness):
    contrast = witness/(2*math.sqrt(2))
    assert 1/math.pi < contrast < 1
    lo, hi = 0., math.pi
    for _ in range(80):
        middle = (lo+hi)/2
        if sinc(middle) > contrast:
            lo = middle
        else:
            hi = middle
    width = (lo+hi)/(2*math.pi*frequency)
    assert abs(sinc(math.pi*frequency*width)-contrast) < 1e-13
    rms = math.sqrt(-2*math.log(contrast))/(2*math.pi*frequency)
    return {"contrast_from_this_witness": round(contrast, 10),
            "rectangular_full_width_max_us": round(width*1e6, 8),
            "gaussian_sigma_max_us": round(rms*1e6, 8)}


def calculate():
    planck = 6.62607015e-34
    mass = 1.67492750056e-27
    gamma = 1.83247174e8
    wavelength = .55e-9
    field_integral_per_amp = 250e-6    # 250 mT mm per ampere
    velocity = planck/(mass*wavelength)
    out = {"references":{"experiment":"10.1103/PhysRevApplied.22.L031005",
                          "author_supplement":"https://arxiv.org/html/2404.07967v2",
                          "constants":"2022 CODATA, neutron mass and gyromagnetic ratio"},
           "neutron_velocity_m_s": round(velocity, 9),
           "spin_coil_predicted_period_A": round(2*math.pi*velocity/(gamma*field_integral_per_amp), 9),
           "balanced_low_frequency_focus_mm": 85*45/(50-45), "settings":{}}
    for name, f1, f2, distance, witness in (("Anger",45000,50000,70.,2.40),
                                            ("Timepix3",150000,200000,10.,2.32)):
        fm = 2*(f2-f1)
        compensating_step = gamma*field_integral_per_amp*.01/(2*math.pi*fm)
        for relative in (.99, 1., 1.03):
            v = velocity/relative
            assert abs(gamma*field_integral_per_amp*.01/v-2*math.pi*fm*compensating_step/v)<1e-14
        assert abs(math.cos(2*math.pi*fm*100e-6)-1)<1e-14
        out["settings"][name] = {
              "modulation_hz":fm, "predicted_spatial_period_mm":round(velocity/fm*1000, 9),
              "paper_scan_extent_mm":distance, "predicted_cycles_over_that_extent":round(distance*1e-3*fm/velocity, 9),
              "predicted_compensating_mm_for_0_01_A":round(compensating_step*1000, 9),
              "reported_fitted_S":witness, "reported_uncertainty":.02,
              "model_bounds_using_central":width_bound(fm,witness),
              "model_bounds_using_S_minus_reported_error":width_bound(fm,witness-.02)}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opt = parser.parse_args()
    data = (json.dumps(calculate(), indent=2, allow_nan=False)+"\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if opt.check:
        if path.read_bytes() != data:
            raise SystemExit("2400 independent result mismatch")
    else:
        with path.open("xb") as file:
            file.write(data)
    print("2400 independent", hashlib.sha256(data).hexdigest()[:12])
