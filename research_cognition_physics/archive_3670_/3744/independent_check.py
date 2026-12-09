"""Read published heterodyne windows and test reciprocal two-cavity readout."""
import argparse
import hashlib
import json
import math
import runpy
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = ("alpha", "beta", "gamma")
COLORS = ("blue", "purple", "green")

def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))

def extract(path):
    with zipfile.ZipFile(path) as archive:
        def trace(color, coord):
            data = archive.read("dataset/plot data/fig 4/a/lin_" + color + "_" + coord + ".txt")
            return np.fromstring(data.decode("ascii"), sep=" ")
        traces = {col:(trace(col,"x"), trace(col,"y")) for col in COLORS}
    bx, by = traces["blue"]
    maxima = [i for i in range(1, len(by)-1) if by[i-1] < by[i] >= by[i+1]]
    indices = []
    for i in sorted(maxima, key=lambda i:-by[i]):
        if all(abs(bx[i]-bx[j]) >= 12e6 for j in indices):
            indices.append(i)
        if len(indices) == 3:
            break
    assert len(indices) == 3
    centers = sorted(float(bx[j]) for j in indices)
    windows = {}
    for width in (1.5, 2.5, 3.5):
        areas = {}
        for col, (freq, level) in traces.items():
            assert np.all(np.diff(freq) > 0)
            power = 10**(level/10)
            row = []
            for center in centers:
                a, b = center-width*1e6, center+width*1e6
                assert freq[0] <= a < b <= freq[-1]
                sel = (freq>a) & (freq<b)
                xx = np.concatenate(([a],freq[sel],[b]))
                yy = np.concatenate(([np.interp(a,freq,power)],power[sel],[np.interp(b,freq,power)]))
                assert np.all(np.isfinite(yy)), "unmeasured point in a registered integration window"
                row.append(float(np.sum((yy[1:]+yy[:-1])*np.diff(xx)/2)))
            areas[col] = row
        windows[str(width)] = areas
    return {"source_file_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "centers_Hz_from_blue":centers, "linear_area":windows}

def run(v):
    data = v["published_trace_windows"]
    double = {}
    for width, table in data["linear_area"].items():
        pg = [p/g for p,g in zip(table["purple"], table["green"])]
        ratios = [pg[0]/pg[1], pg[2]/pg[1]]
        double[width] = {"purple_over_green_by_mode":pg,
                          "double_ratios_alpha_over_beta_and_gamma_over_beta":ratios,
                          "admissible_uniform_fractional_area_error_for_sign":
                              [(math.sqrt(r)-1)/(math.sqrt(r)+1) for r in ratios]}
    mat = {}
    for j, mode in enumerate(MODES):
        left = v["left_kHz"][j]
        right = v["right_abs_kHz"][j] * v["relative_sign_from_figure3"][j]
        common = (left+right)/2
        cross = (left-right)/2
        t = v["test_tunnel_coefficient_kHz"]
        mat[mode] = {"self_kHz":common, "cross_kHz":cross,
                     "cross_fraction":cross**2/(common**2+cross**2),
                     "difference_to_sum_motion_PSD_for_test_tunnel":(t/common)**2}
    # Finite calibration mixing angle; exact blind Pauli-vector displacement.
    th = math.radians(v["illustrative_calibration_mixing_angle_deg"])
    z1 = -math.sin(2*th)
    x1 = math.cos(2*th)
    assert abs(z1*math.cos(2*th)+x1*math.sin(2*th)) < 1e-15
    near, contrast = v["thermal_simulation_near_and_near_minus_far_K"]
    a = v["slope_measured_pm_per_uW"]
    b = a * (1-contrast/near)
    step = v["illustrative_redistribution_uW"]
    return {"area_comparison":double, "local_coupling_projection":mat,
            "second_heater_mirror_scenario_only":{
                "near_far_pm_per_uW":[a,b], "condition_number":(a+b)/(a-b),
                "differential_bare_wavelength_displacement_pm":2*step*(a-b)},
            "tuned_doublet_response_separation_kHz_finite_angle_null":
                2*x1*v["test_tunnel_coefficient_kHz"],
            "nominal_cavity_temperature_rise_from_measured_slope_and_model_K":
                v["slope_measured_pm_per_uW"]*v["heating_power_uW"]/v["slope_simulated_pm_per_K"]}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source-zip", type=Path)
    parser.add_argument("--extract", action="store_true", help="print original-data reduction")
    args = parser.parse_args()
    if args.extract:
        if args.source_zip is None:
            parser.error("--extract requires --source-zip")
        print(json.dumps(extract(args.source_zip), indent=2))
    else:
        inputs = read("independent_inputs.json")
        compare = runpy.run_path(str(HERE.parent / "3728" / "check.py"))["compare"]
        if args.source_zip:
            compare(extract(args.source_zip), inputs["published_trace_windows"])
        result = run(inputs)
        if args.check:
            compare(result, read("independent_results.json"))
            print("PASS 3744 independent RF window test and hidden tunnel-modulation response")
        else:
            print(json.dumps(result, indent=2))
