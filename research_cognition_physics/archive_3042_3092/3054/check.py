"""Audit independent prompt-acceleration ports with fixed source and stacking rules."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def width_needed(gv, gh, yv, yh, bv, bh):
    """Smallest worst standardized residual for a common multiplicative response."""
    determinant = yv * gh - yh * gv
    worst = abs(determinant) / (gh*bv + gv*bh)
    direction = math.copysign(1.0, determinant)
    gain = (yv - direction*worst*bv) / gv
    assert math.isclose(abs(yh - gh*gain)/bh, worst)
    return worst, gain


def released_fraction(x, shape):
    x = min(1., max(0., x))
    if shape == "sine_squared":
        return x - math.sin(2*math.pi*x)/(2*math.pi)
    if x <= .5:
        return 2*x*x
    return 1-2*(1-x)**2


def main_result():
    inputs = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    q = inputs["kimura_2021"]
    v, h = q["fnet_vertical"], q["hinet_horizontal"]
    gv, gh = v["synthetic_nm_s2"], h["synthetic_nm_s2"]
    yv, yh = v["obs_nm_s2"], h["obs_nm_s2"]
    bv, bh = v["stack_background_nm_s2"], h["stack_background_nm_s2"]
    worst, gain = width_needed(gv,gh,yv,yh,bv,bh)
    corrected, corrected_gain = width_needed(gv,gh*q["horizontal_point_source_factor_for_inversion"],yv,yh,bv,bh)
    rounding = inputs["report_shape_for_last_digit_sensitivity"]
    e = rounding["amplitude_half_range_nm_s2"]
    signed_corners = itertools.product((-1,1), repeat=6)
    lower_after_rounding = min(width_needed(
        gv+a*e,gh+b*e,yv+c*e,yh+d*e,
        bv+i*rounding["noise_half_range_vertical"],
        bh+j*rounding["noise_half_range_horizontal"])[0]
        for a,b,c,d,i,j in signed_corners)
    h_factor = [(yh-m*bh)/(yv+m*bv)*gv/gh for m in [1.,2.]]
    h_upper = [(yh+m*bh)/(yv-m*bv)*gv/gh for m in [1.,2.]]
    analytical = inputs["analytic_example"]
    cp, cs = analytical["P_m_s"], analytical["S_m_s"]
    ex = 2*cs*analytical["integrated_Bxz_sinv"]*1e9
    ez = 2*cs**2/cp*analytical["integrated_Bzz_sinv"]*1e9
    test_gain = np.linspace(0,1.5,32769)
    discrete = np.min(np.maximum(abs(gv*test_gain-yv)/bv,abs(gh*test_gain-yh)/bh))
    assert worst <= discrete + 1e-12 < worst + .002
    assert lower_after_rounding > 4.5 and corrected > 3.
    return {
        "vertical_trained_gain":yv/gv,
        "heldout_H_nm_per_s2":gh*yv/gv,
        "H_observed_nm_per_s2":yh,
        "H_predicted_one_vertical_width_range":[gh*(yv-bv)/gv,gh*(yv+bv)/gv],
        "H_observed_one_background_width_range":[yh-bh,yh+bh],
        "relative_horizontal_to_vertical_response":(yh/yv)/(gh/gv),
        "relative_H_to_V_response_at_one_and_two_widths":list(zip(h_factor,h_upper)),
        "best_worst_background_widths_and_gain":[worst,gain],
        "lower_worst_width_with_last_digit_rounding":lower_after_rounding,
        "best_worst_background_widths_after_horizontal_075_and_gain":[corrected,corrected_gain],
        "reported_observed_snr_H_V":[yh/bh,yv/bv],
        "static_surface_change_nm_s2":10*inputs["static_grace"]["backarc_extreme_microgal"],
        "fractions_not_signals_at_H_first_V_first_last_s":[[time,
            released_fraction(time/q["source_duration_s"],"sine_squared"),
            released_fraction(time/inputs["vallee_2017"]["duration_s"],"triangular")]
            for time in [49,70,170,180]],
        "affine_tide_ideal_surface_response_H_Z_nm_s2":[ex,ez],
        "same_field_half_shear_modulus_fixed_cp_response_H_Z_nm_s2":[ex/math.sqrt(2),ez/2],
    }


def matches(a,b):
    if isinstance(a,dict):
        return a.keys() == b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-13,rel_tol=1e-12)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    how=parser.add_mutually_exclusive_group(required=True)
    how.add_argument("--check",action="store_true")
    how.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=main_result()
    target=HERE/"results.json"
    if args.write:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        assert matches(result,json.loads(target.read_text(encoding="utf8")))
        print("3054 checks passed")
