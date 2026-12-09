"""Asteria et al. published rates. No network, fitting or package dependencies."""
import argparse
import cmath
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def pulse_weight_ratio(line, drive, duration, velocity_end_kicks=False):
    def integral(frequency):
        if abs(frequency) < 1e-12:
            return duration
        z = 2j*math.pi*frequency
        return (cmath.exp(z*duration)-1)/z
    upper, lower = integral(line+drive), integral(line-drive)
    sine = (upper-lower)/(2j)
    cosine = (upper+lower)/2
    if velocity_end_kicks:
        sine += (cmath.exp(2j*math.pi*line*duration)*math.cos(2*math.pi*drive*duration)-1)/(2*math.pi*drive)
    return abs(sine/cosine)**2


def compute(cfg):
    ports = cfg["exact_frequency_comparison"]
    frequencies = cfg["frequency_hz"]
    rows = []
    for i, f in enumerate(frequencies):
        x, y, plus, minus = [ports[k]["rate_hz"][i] for k in ("x","y","plus","minus")]
        widths = [ports[k]["width_hz"][i] for k in ("x","y","plus","minus")]
        residual = plus+minus-x-y
        denominator = math.hypot(*widths)
        rows.append({"frequency_hz": f, "linear_sum": x+y, "circular_sum": plus+minus,
                     "residual": residual, "diagonal_width": denominator,
                     "box_width": sum(widths), "diagonal_standardized": residual/denominator,
                     "positive_chirality_prediction_from_three": x+y-minus,
                     "positive_chirality_measured": plus})
    special = frequencies.index(400)
    x, y, plus, minus = [ports[k]["rate_hz"][special] for k in ("x","y","plus","minus")]
    ex, ey, ep, em = [ports[k]["width_hz"][special] for k in ("x","y","plus","minus")]
    inferred = 400*math.sqrt(y/(plus+minus-x))
    upper = 400*math.sqrt((y+ey)/(plus-ep+minus-em-x-ex))
    pulse_ratio = pulse_weight_ratio(inferred, 400, cfg["rectangular_pulse_s"])
    assert math.isclose(pulse_ratio, (plus+minus-x)/y, rel_tol=1e-12)
    kick_line = 400*math.sqrt(pulse_ratio)
    assert math.isclose(pulse_weight_ratio(kick_line, 400, cfg["rectangular_pulse_s"], True),
                        pulse_ratio,rel_tol=1e-12)
    t = cfg["integrated_chiral_comparison"]
    lo, mid, hi = t
    u = (mid["floquet_khz"]-lo["floquet_khz"])/(hi["floquet_khz"]-lo["floquet_khz"])
    background = (1-u)*lo["fitted_chirality"]+u*hi["fitted_chirality"]
    widths = [(1-u)*lo["fit_width"], mid["fit_width"], u*hi["fit_width"]]
    after_subtraction = mid["fitted_chirality"]-background
    total_pred = sum(r["linear_sum"] for r in rows)
    total_obs = sum(r["circular_sum"] for r in rows)
    return {"trace": {"rows": rows, "equal_weight_mean_linear_hz": total_pred/len(rows),
                      "equal_weight_mean_circular_hz": total_obs/len(rows),
                      "relative_bin_sum_difference": total_obs/total_pred-1,
                      "outside_one_width_per_rate": [r["frequency_hz"] for r in rows
                                                      if abs(r["residual"])>r["box_width"]],
                      "descriptive_chi2_diagonal": sum(r["diagonal_standardized"]**2 for r in rows)},
            "finite_pulse_400_hz_conditional": {"required_y_sin_to_cos": pulse_ratio,
                "effective_line_hz": inferred, "effective_line_upper_box_hz": upper,
                "including_kicks_rms_line_hz": kick_line,
                "including_kicks_rms_lower_box_hz": 400**2/upper,
                "test_at_300hz_no_kicks_and_with_kicks":
                    [pulse_weight_ratio(300,400,cfg["rectangular_pulse_s"],kicks) for kicks in (False,True)],
                "direct_pulse_test": [pulse_weight_ratio(line, 400, cfg["rectangular_pulse_s"])
                                      for line in (160, 300, 400, 500)]},
            "signed_integrated_output": {"linear_interpolation_weight_upper": u,
                "background_from_trivial_controls": background,
                "middle_pred_unit_C_plus_background": 1+background,
                "central_minus_background": after_subtraction,
                "one_width_per_fit_interval": [after_subtraction-sum(widths), after_subtraction+sum(widths)],
                "diagonal_width_if_independent": math.hypot(*widths)}}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-10,abs_tol=3e-12)


if __name__=="__main__":
    argv = argparse.ArgumentParser(description=__doc__)
    argv.add_argument("--check",action="store_true")
    result = compute(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    path = HERE/"results.json"
    if argv.parse_args().check:
        if not equal(result,json.loads(path.read_text(encoding="utf-8"))):
            raise SystemExit("3637: mismatch")
        print("3637: OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
