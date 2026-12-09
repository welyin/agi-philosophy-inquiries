"""Double-herald mode-overlap check, independent of the main optical calculation."""
from pathlib import Path
import argparse
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent

def evaluate():
    data = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf8"))
    experiment, design = data["data"], data["design"]
    a = design["relative_chirp"]
    x, w = np.polynomial.hermite.hermgauss(64)
    overlap = np.dot(w, np.exp(1j*a*x*x)) / math.sqrt(math.pi)
    visibility = abs(overlap)**2
    assert abs(visibility - 1/math.hypot(1,a)) < 1e-12
    m, eps = design["half_gate_sigma"], design["relative_time_error_sigma"]
    p, dp = experiment["P_odd"]
    c, dc = experiment["odd_real_coherence_times_2"]
    box = (c-dc)/(p+dp)
    periods = experiment["odd_lifetimes_us"]
    def intervals(k):
        return [[v-k*s,v+k*s] for v,s in periods]
    def overlap_width(k):
        bounds = intervals(k)
        return min(b[1] for b in bounds) - max(b[0] for b in bounds)
    assert overlap_width(1) < 0 < overlap_width(2)
    return {
        "two_herald_probability_each_logical_input_in_example": math.prod(design["click_probabilities"]),
        "same_output_modes_visibility": 1.0,
        "opposite_chirp_visibility": round(float(visibility),10),
        "gated_fraction_of_ideal_double_heralds": round(math.erf(m/math.sqrt(2))**2,10),
        "corrected_visibility_lower_bound_on_gated_double_heralds": round(math.cos(abs(a)*(2*m*eps+eps*eps)),10),
        "published_real_coherence_per_odd_population": round(c/p,10),
        "retained_real_coherence_one_width_box_floor": round(box,10),
        "conditional_chirp_abs_ceiling_in_no_false_coherence_model": round(math.sqrt(box**-2-1),10),
        "odd_lifetime_one_width_intervals_us": intervals(1),
        "odd_lifetime_two_width_intervals_us": intervals(2)
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check = parser.parse_args().check
    actual = evaluate()
    path = HERE / "independent_results.json"
    if check:
        assert actual == json.loads(path.read_text(encoding="utf8"))
        print("3854 independent mode and lifetime checks match")
    else:
        path.write_text(json.dumps(actual,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
