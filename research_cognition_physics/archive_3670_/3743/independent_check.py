"""Bound the tracked optical eigenfrequency under a uniform elastic dilation."""
import argparse
import json
import math
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent

def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))

def material(wavelength_nm, temperature, rows):
    wave = wavelength_nm / 1000
    pars = [sum(row[col] * temperature**deg for deg, row in enumerate(rows)) for col in range(6)]
    strength, poles = pars[:3], pars[3:]
    susceptibility = sum(a * wave**2 / (wave**2 - p**2) for a, p in zip(strength, poles))
    n = math.sqrt(1 + susceptibility)
    dn = -sum(a * wave * p**2 / (wave**2 - p**2)**2 for a, p in zip(strength, poles)) / n
    return n, n - wave * dn

def run():
    inputs = read("independent_inputs.json")
    beams = read(inputs["beam_input"])
    a, b = beams["A"], beams["B"]
    la, lb = a["lambda_nm"], b["lambda_nm"]
    fa, fb = a["f_m_GHz"], b["f_m_GHz"]
    scale_m = fa / fb
    scale_o = lb / la
    c = beams["c_m_s"]
    rows = inputs["sellmeier_table5_rows_power_T_columns_S123_lambda123"]
    out = {}
    for temp, anchor in zip(inputs["prism_temperatures_K"], inputs["sold_table2_index_at_1p5um"]):
        n0, _ = material(1500, temp, rows)
        assert abs(n0 - anchor) < 2e-5
        na, nga = material(la, temp, rows)
        nb, _ = material(lb, temp, rows)
        lo, hi = la * scale_m, la
        for _ in range(65):
            mid = (lo + hi)/2
            if mid / material(mid, temp, rows)[0] < scale_m * la / na:
                lo = mid
            else:
                hi = mid
        maxwave = (lo+hi)/2
        allowed_scales = [scale_o * na / nb, scale_o]
        assert la * scale_m <= maxwave < lb
        out[str(temp)] = {
            "table2_anchor_index_abs_residual":abs(n0-anchor),
            "bulk_phase_index":na, "bulk_group_index":nga,
            "dilation_response_magnitude_interval":[na/nga, 1.],
            "optically_allowed_uniform_scale_ratio":allowed_scales,
            "forward_wavelength_interval_nm":[la*scale_m, maxwave],
            "least_optical_mismatch_nm":lb-maxwave,
            "least_optical_mismatch_GHz":c*(1/maxwave-1/lb),
            "measured_index_increment_of_fit":nb-na,
            "necessary_material_index_increment": na*(scale_o/scale_m-1),
            "required_C_over_rho_ratio_if_uniform_elastic_speed_changes":
                [(scale/scale_m)**2 for scale in allowed_scales],
        }
    dw = inputs["half_printed_wavelength_unit_nm"]
    df = inputs["half_printed_mechanical_unit_GHz"]
    least_clock_log = math.log((fb-df)/(fa+df))
    most_optical_log = math.log((la+dw)/(lb-dw))
    required = math.log(fb/fa)/math.log(la/lb)
    return {"observed_optical_shift_GHz":c*(1/lb-1/la),"uniform_mechanical_scale":scale_m,
        "measured_log_responses_optical_over_mechanical":1/required,
        "necessary_bulk_ng_over_n_somewhere_between_lambdas":required,
        "necessary_bulk_ng_over_n_with_printed_rounding":least_clock_log/most_optical_log,
        "necessary_index_ratio_at_nominal_centers":scale_o/scale_m, "bulk":out}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = run()
    if parser.parse_args().check:
        compare = runpy.run_path(str(HERE.parent / "3728" / "check.py"))["compare"]
        compare(result, read("independent_results.json"))
        print("PASS 3743 Maxwell finite-size inequality, independent material fit and elastic compensation")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))