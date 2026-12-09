"""Conditional out-of-frequency predictions for the two O3 Virgo NCals."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def simple_geometry_ratio(near_distance, far_distance):
    # Eq. 8: finite rotor and test-mass correction to d^-4.
    g = DATA["geometry_m"]
    outer, inner = g["active_outer_radius"], g["active_inner_radius"]
    angle = g["arm_angle_rad"]
    correction_m2 = (25/54*(outer**6-inner**6)/(outer**4-inner**4)
                     + (45/8*math.sin(angle)**2-5/2)*g["mirror_radius"]**2
                     + (15/8*math.cos(angle)**2-25/24)*g["mirror_axial_thickness"]**2
                     - 25/72*g["active_axial_thickness"]**2)
    return ((near_distance/far_distance)**4 * (1+correction_m2/far_distance**2)
            / (1+correction_m2/near_distance**2))


def calculate():
    near, far = DATA["table3_realistic_strain_times_signal_hz_squared_near_far"]
    d_near, d_far = DATA["d_near_m"], DATA["d_far_m"]
    rows, relative = [], []
    round_a = DATA["display_half_increment_amplitude"]
    for line in DATA["lines"]:
        f = line["f_hz"]
        a, low, high = line["amplitude"]
        phase, p_low, p_high = line["phase_mrad"]
        reference = math.sqrt(low * high)
        p_reference = (p_low + p_high) / 2
        z = complex(math.log(a / reference), (phase - p_reference) / 1000)
        relative.append(z)
        model_h = far / f**2
        actual_h = a * model_h
        pred = reference * math.exp(relative[0].real)
        phi_hat = p_reference + 1000 * relative[0].imag
        lo = math.log((a-round_a) / math.sqrt((low+round_a)*(high+round_a)))
        hi = math.log((a+round_a) / math.sqrt((low-round_a)*(high-round_a)))
        rows.append({
            "signal_hz": f, "near_log_interpolant_amplitude": reference,
            "near_phase_interpolant_mrad": p_reference,
            "normalized_log_far_near": z.real, "relative_phase_mrad": 1000*z.imag,
            "scaled_strain_far_over_near": (far / near) * math.exp(z.real),
            "table3_far_model_strain": model_h, "reconstructed_far_strain": actual_h,
            "reconstructed_far_equivalent_displacement_m": DATA["arm_m"] * actual_h,
            "train31_predicted_far_amplitude_ratio": pred,
            "train31_predicted_far_strain": model_h * pred,
            "train31_predicted_far_phase_mrad": phi_hat,
            "far_measured_over_train31_prediction_minus_one": a/pred - 1,
            "far_phase_minus_train31_prediction_mrad": phase - phi_hat,
            "log_interval_from_last_place": [lo, hi]
        })
    f0, f1, f2 = [r["signal_hz"] for r in rows]
    w = (f1-f0) / (f2-f0)
    z_mid = (1-w)*relative[0] + w*relative[2]
    closure = relative[1] - z_mid
    intervals = [r["log_interval_from_last_place"] for r in rows]
    closure_interval = [intervals[1][j] - (1-w)*intervals[0][1-j] - w*intervals[2][1-j]
                        for j in (0, 1)]
    # Each complex datum differs from a line by at most |closure|/2
    # if that line is the endpoint interpolant shifted by closure/2.
    residuals = [-closure/2, closure/2, -closure/2]
    assert abs((relative[1]-residuals[1]) - ((1-w)*(relative[0]-residuals[0])
                                              + w*(relative[2]-residuals[2]))) < 1e-13
    mid = rows[1]
    predicted_a = mid["near_log_interpolant_amplitude"] * math.exp(z_mid.real)
    error_phase = 4 * DATA["display_half_increment_phase_mrad"]
    return {
        "nominal_table3_far_near": far / near,
        "leading_quadrupole_far_near": (d_near / d_far)**4,
        "finite_simple_geometry_far_near": simple_geometry_ratio(d_near, d_far),
        "common_distance_log_sensitivity_per_m": 4*(1/d_near-1/d_far),
        "rows": rows,
        "endpoints_predict_35": {
            "upper_frequency_weight": w, "predicted_far_amplitude_ratio": predicted_a,
            "predicted_far_strain": mid["table3_far_model_strain"]*predicted_a,
            "predicted_far_phase_mrad": mid["near_phase_interpolant_mrad"]+1000*z_mid.imag,
            "observed_over_predicted_minus_one": math.expm1(closure.real),
            "log_magnitude_closure": closure.real, "phase_closure_mrad": 1000*closure.imag,
            "minimax_uniform_complex_log_residual": abs(closure)/2,
            "minimax_uniform_log_magnitude_residual": abs(closure.real)/2,
            "minimax_uniform_phase_residual_mrad": 500*abs(closure.imag),
            "log_closure_last_place_interval": closure_interval,
            "phase_closure_last_place_interval_mrad": [1000*closure.imag-error_phase,
                                                      1000*closure.imag+error_phase],
            "minimax_lower_even_after_rounding": math.hypot(closure_interval[0],
                                                abs(closure.imag)-error_phase/1000)/2}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = json.dumps(calculate(), ensure_ascii=False, indent=2) + "\n"
    path = HERE / "results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == json.loads(result)
        print("3292 OK")
    else:
        path.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
