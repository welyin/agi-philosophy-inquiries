"""Transfer an independently calibrated Cs clock and atom force to a K holdout."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def coefficients(config):
    t = config["source_temperature_K"] / config["reference_K"]
    b = config["ambient_K"] / config["reference_K"]
    d4 = t**4 - b**4
    dynamic_factor = 1 + config["dynamic_clock_epsilon"][0] * (t**6-b**6)/d4
    alpha = 4 * math.pi * config["epsilon0_F_m"] * config["Cs_ground_volume_A3"][0] * 1e-30
    mass = config["Cs133_mass_u"] * config["atomic_mass_unit_kg"]
    b_cs = alpha * config["E300_V_m"]**2 / (2*mass) * d4
    d_cs = config["beta_dc_indirect"][0] * d4 * dynamic_factor
    r = (config["K_ground_volume_A3"][0] / config["Cs_ground_volume_A3"][0]
         * config["Cs133_mass_u"] / config["K39_mass_u"])
    return b_cs, d_cs, -config["c_m_s"]**2 * d_cs / b_cs, r, dynamic_factor


def potassium(a_cs, clock_accel, clock_ratio, force_ratio):
    return a_cs + (force_ratio-1)*(clock_accel-a_cs)/(clock_ratio-1)


def calculate(p):
    b_cs, d_cs, rho, r, dynamic = coefficients(p)
    a = p["synthetic_Cs_acceleration_m_s2"]
    length, c = p["differential_baseline_m"], p["c_m_s"]
    grad_w = a / b_cs
    assert abs(grad_w)*length < 1  # a linear view factor can fit a single baseline.
    y = d_cs * grad_w * length
    A = -c*c*y/length
    force_err = p["force_each_halfwidth_m_s2"]
    clock_err = p["fractional_clock_difference_halfwidth"] * c*c/length
    rel = p["coefficient_relative_halfwidth_for_joint_design"]
    corners = [potassium(aa, Aq, rho*(1+u*rel), r*(1+v*rel))
               for aa,Aq,u,v in itertools.product([a-force_err,a+force_err],
                    [A-clock_err,A+clock_err], [-1,1], [-1,1])]
    # Identity with an arbitrary added common weak-field acceleration.
    for g in [-2e-6, 0, 5e-6]:
        np.testing.assert_allclose(potassium(a+g,A+g,rho,r), r*a+g, rtol=1e-13)
    pred = [min(corners),max(corners)]
    metric_read = [a-2*force_err, a+2*force_err]  # calibrated Cs plus independent K read
    full_read = [pred[0]-force_err, pred[1]+force_err]
    assert full_read[0] > metric_read[1]
    beta, sigb = p["beta_dc_indirect"]
    betah, sigbh = p["beta_direct_holdout"]
    n, sign = p["force_exponent_holdout_author_manuscript"]
    return {
        "force_response_Cs_per_view_gradient_m2_s2":b_cs,
        "fractional_clock_response_per_view_factor":d_cs,
        "clock_dynamic_multiplier":dynamic,
        "thermal_clock_acceleration_over_Cs_acceleration":rho,
        "K39_over_Cs133_thermal_acceleration":r,
        "mock_view_factor_change":grad_w*length,
        "mock_fractional_clock_difference":y,
        "pure_metric_fractional_clock_difference":-a*length/c**2,
        "mock_predicted_K_accel_m_s2":potassium(a,A,rho,r),
        "after_calibration_K_true_interval_m_s2":pred,
        "observable_K_interval_m_s2":full_read,
        "metric_only_K_interval_m_s2_using_Cs_force":metric_read,
        "beta_difference_over_combined_width":abs(betah-beta)/math.hypot(sigb,sigbh),
        "quartic_force_exponent_difference_over_reported_width":abs(n-4)/sign,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    if args.check:
        saved = json.loads((HERE/"results.json").read_text(encoding="utf8"))
        assert result.keys() == saved.keys()
        for k in result:
            np.testing.assert_allclose(result[k],saved[k],rtol=2e-13,atol=0)
        print("3708 clock, force, mixed transfer and held-out windows verified")
    else:
        print(json.dumps(result,indent=2))
