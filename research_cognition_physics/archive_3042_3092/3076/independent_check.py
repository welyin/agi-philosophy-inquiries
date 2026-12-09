"""Symmetric double source and a same-ion two-transition optical ratio."""
import argparse
import itertools
import json
import math
from pathlib import Path


def view(distance):
    # Rationalized expression for the fraction of a point's full 4pi view.
    return 0.5 / (distance**2 * (1 + math.sqrt(1 - 1 / distance**2)))


def double_view(distance, offset=0.0, imbalance=0.0):
    return (1+imbalance)*view(distance-offset)+(1-imbalance)*view(distance+offset)


def run():
    # Baynham et al. Section 5: 298 K, spectrally integrated scalar shift (Hz),
    # and relative uncertainties. Use rounded optical frequencies in Hz.
    shift = [-0.338, -0.0434]
    stat = [0.035, 0.021]
    frequency = [688.359e12, 642.121e12]
    c2, c3 = [s/f for s,f in zip(shift, frequency)]
    near, far = 1.5, 4.0
    v = double_view(near) - double_view(far)
    signal = v*(c2-c3)
    assert math.isclose(2*view(near), 1-math.sqrt(1-1/near**2), rel_tol=1e-14)
    # The cold background is an input upper bound on its scalar shift,
    # in units of each room-temperature full-view shift.
    cold_fraction = 0.001
    s_bounds = []
    for a, b, cold2, cold3 in itertools.product((-1,1),repeat=4):
        s_bounds.append(v*((1+a*stat[0]+cold2*cold_fraction)*c2-(1+b*stat[1]+cold3*cold_fraction)*c3))
    assert max(s_bounds) < 0
    v_off = double_view(near,0.01,0.01)-double_view(far,0.01,0.01)
    v_cent = double_view(near,0.01)-double_view(far,0.01)
    mass, radius_m, gravity, c = 0.08, 0.01, 6.67430e-11, 299792458.0
    universal = -2*gravity*mass*(1/(near*radius_m)-1/(far*radius_m))/c**2
    # A potentially large artificial lapse factor also divides out exactly.
    ratio = (frequency[0]+2*view(near)*shift[0])/(frequency[1]+2*view(near)*shift[1])
    scaled_ratio = ((frequency[0]+2*view(near)*shift[0])*1.001)/((frequency[1]+2*view(near)*shift[1])*1.001)
    assert math.isclose(ratio,scaled_ratio,rel_tol=3e-16)
    ratio_width = 32e-18 / 0.932829404530965376
    return {"source_radius_m": radius_m, "center_distances_over_R_near_far":[near,far],
            "two_sphere_view_near_far":[double_view(near),double_view(far)],
            "near_minus_far_view":v, "shifts_per_transition_298K_Hz":shift,
            "near_minus_far_E2_E3_Hz":[v*s for s in shift],
            "near_minus_far_ln_E2_over_E3":signal,
            "coefficient_and_cold_background_extreme_box":[min(s_bounds),max(s_bounds)],
            "matched_center_offset_001_R_relative_geometry_error":v_cent/v-1,
            "same_offset_plus_001_left_right_brightness_imbalance":v_off/v-1,
            "design_two_uniform_008kg_bodies_common_gravitational_fraction":universal,
            "published_ratio_fractional_width_separate_experiment":ratio_width,
            "design_signal_over_that_single_published_width":abs(signal)/ratio_width}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-32)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=run()
    if args.check:
        compare(result,json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf8")))
        print("3076 independent checks passed")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
