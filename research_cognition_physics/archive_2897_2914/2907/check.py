"""Two translated writes on the same Klein--Gordon field, including the radar read."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def calculate():
    cfg = read("inputs.json")
    source = read(cfg["source"])
    source_data = read(cfg["old_source_results"])
    optics = read(cfg["old_read"])
    optics_data = read(cfg["old_read_results"])
    free = read((HERE/cfg["source"]).parent/source["original_measurement"])
    lx, ly = read((HERE/cfg["old_read"]).parent/optics["torus"])["rectangles_in_inverse_higgs_mass"]["narrow"]
    lz = read((HERE/cfg["old_read"]).parent/optics["geometry"])["normal_length_in_inverse_mass"]
    width, late = free["width"], max(free["anchor_times"])
    length = source["arm_separation"]
    assert length == ly/2 and free["early_strength"] == 1
    kappa, seconds = optics_data["kappa"], optics_data["proper_time_unit_s"]
    shift = cfg["reference_shift_y"]
    ell = optics["mirror_distance"]
    cut = cfg["mode_cut"]
    n = np.arange(-cut, cut+1)
    k = 2*math.pi*n/ly
    omega = np.hypot(1,k)
    normalization = (151/315)*ly/width
    weight = np.sinc(n*width/ly)**8/normalization * (1-(-1.)**n)
    transfer = weight*k**2/(4*lx*ly*lz*omega**2)
    phase = np.cos(k*shift)
    parity_tail = 4*(ly/(math.pi*width))**8/(7*cut**7*normalization)
    scale = cfg["common_write_scale"]
    bias = cfg["holdout_mean_source_sign"]
    def sinc(x):
        return np.sinc(x/np.pi)

    def optics_at(h, end):
        assert 2*h+2*ell <= late and end<=late
        a = end/2*(1-sinc(2*omega*end))
        b = ell*h*h*(1-sinc(omega*h)**2*sinc(2*omega*ell)*np.cos(2*omega*(h+ell)))
        return (float(transfer@a),float(transfer@b),
                float(2*(transfer*phase)@a),float(2*(transfer*phase)@b))

    first, radar, increment, radar_cross = optics_at(optics["h"],cfg["second_shear_window"])
    assert math.isclose(radar*kappa*seconds,
                        source_data["inherited_first_order_differential_radar_seconds"],rel_tol=2e-10)
    assert math.isclose(first*kappa/seconds,
                        source_data["inherited_first_order_shear_increment_per_s"],rel_tol=2e-10)
    blank = max(abs(float(weight.sum())-1), abs(float(weight@phase)))
    assert blank < 2e-14
    _, baseline, _, holdout = optics_at(cfg["holdout_clock_step"],cfg["second_shear_window"])
    common = scale**2*2*baseline
    contrast = scale**2*bias*holdout
    max_ih = cfg["second_shear_window"]*2*parity_tail/(4*lx*ly*lz)
    max_ir = 2*ell*cfg["holdout_clock_step"]**2*2*parity_tail/(4*lx*ly*lz)
    assert abs(increment)>max_ih and abs(holdout)>max_ir
    late_gap = min(abs(shift-free["y_shift"]),length-abs(shift-free["y_shift"]))-4*width
    assert late + 2*free["pulse_width"] < late_gap
    return {"spectral_weight_tail":parity_tail, "initial_norm_overlap_numerical_defect":blank,
            "reference_to_late_support_gap":late_gap,
            "standing_shear_cross_over_kappa":increment, "cross_shear_tail":max_ih,
            "cross_radar_old_window_over_kappa":radar_cross,
            "holdout_radar_end":2*cfg["holdout_clock_step"]+2*ell,
            "cross_radar_holdout_over_kappa":holdout, "cross_radar_tail":max_ir,
            "holdout_radar_balanced_over_kappa":common,
            "holdout_radar_biased_over_kappa":common+contrast,
            "holdout_difference_first_order_s":contrast*kappa*seconds,
            "holdout_individual_duration_systematic_s_sufficient":abs(contrast*kappa*seconds)/64,
            "holdout_shear_difference_per_s":scale**2*bias*increment*kappa/seconds,
            "field_work_each_menu_over_mass":scale**2/4,
            "work_without_reference_same_scale_over_mass":scale**2/8}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    obj=calculate()
    if parser.parse_args().check:
        old=read("results.json")
        assert obj.keys()==old.keys()
        for key in obj:
            if key=="initial_norm_overlap_numerical_defect":
                assert abs(obj[key]-old[key]) < 2e-14
            else:
                assert math.isclose(obj[key],old[key],rel_tol=2e-10,abs_tol=0),key
        print("2907 field work, reference shear, held-out radar and source regression passed")
    else:
        print(json.dumps(obj,indent=2,allow_nan=False))
