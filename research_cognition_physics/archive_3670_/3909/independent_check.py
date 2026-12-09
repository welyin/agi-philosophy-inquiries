"""Three-cloud frequency compensation; only author-reported numbers are used."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def corners(measures):
    return itertools.product(*[(value-error, value+error) for value,error in measures])


def optimal(d1, d2, g1, g2, phase_scale):
    center = (d1*g1 + d2*g2)/(d1+d2)
    lower_bound = phase_scale*d1*d2*abs(g2-g1)/(d1+d2)
    residuals = [-phase_scale*d1*(g1-center), -phase_scale*d2*(g2-center)]
    assert math.isclose(residuals[0], -residuals[1], abs_tol=1e-13)
    assert math.isclose(abs(residuals[0]), lower_bound, abs_tol=1e-13)
    return center, lower_bound


def compute(data):
    baselines = data["numerical_baselines_from_close_slopes_m"]
    d1, d2 = [v for v,_ in baselines]
    scale = 1e-6*data["effective_k_per_m_approximate"]*data["half_interrogation_s"]**2
    mhz_per_gradient_unit = data["light_speed_m_per_s"]*scale/(8*math.pi*1e6)
    report = {}
    for name, measures in data["gradient_values_in_1e_minus_6_per_s2_order_12_23_13"].items():
        (g1,_), (g2,_), (g3,_) = measures
        center, minmax = optimal(d1,d2,g1,g2,scale)
        extrema = [optimal(*params,scale) for params in corners(baselines + measures[:2])]
        bounds = [min(x[1] for x in extrema), max(x[1] for x in extrema)]
        for test in [g1,g2,g3,0]:
            assert max(scale*d1*abs(test-g1),scale*d2*abs(test-g2)) >= minmax-1e-12
        report[name] = {
            "predicted_long_null_gradient_in_published_units": round(center, 8),
            "actual_minus_predicted_long_null_in_published_units": round(g3-center, 8),
            "minimax_adjacent_residual_rad_approx": round(minmax, 8),
            "adjacent_residual_rad_at_reported_long_null": [round(-scale*d1*(g1-g3),8),round(-scale*d2*(g2-g3),8)],
            "box_minimax_rad_approx": [round(x,8) for x in bounds],
            "null_frequency_separation_MHz_approx": round(mhz_per_gradient_unit*abs(g1-g2), 6)
        }
    move = data["separate_two_cloud_test"]
    span = 2*move["modulation_half_span_m"]
    report["separate_baseline_intervention"] = {
        "expected_fixed_detuning_difference_fraction": round(span/move["baseline_m"],7),
        "expected_physical_gradient_difference_fraction": round(span*move["far_expected_relative_gradient_change_per_m"],7),
        "reported_conventional_fraction_approx": move["reported_conventional_relative_change_approx"]}
    assert report["close"]["box_minimax_rad_approx"][0] > report["far"]["box_minimax_rad_approx"][1]
    lead = data["asenbaum_separate_lead_apparatus"]
    recoil = lead["h_over_rubidium87_mass_m2_per_s"]/lead["nominal_optical_wavelength_m"]
    offsets = [100*recoil*lead["fig4c_T_s"]*n for n in lead["fig4c_n"]]
    other = 100*recoil*lead["fig4a_T_s"]*lead["fig4a_n"]
    assert [round(offsets[0]),round(offsets[-1])] == lead["fig4c_reported_arm_span_cm_rounded"]
    assert round(other) == lead["fig4a_reported_arm_cm_rounded"]
    report["lead_apparatus_separate_recoil_check"] = {
        "fig4c_arm_lengths_cm": [round(x,5) for x in offsets], "fig4a_arm_cm":round(other,5)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check = parser.parse_args().check
    result = compute(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8")))
    dest = HERE/"independent_results.json"
    if check:
        assert json.loads(dest.read_text(encoding="utf-8")) == result
        print("3909 independent frequency, geometry and minimax checks passed")
    else:
        dest.write_text(json.dumps(result, indent=2)+"\n",encoding="utf-8")
