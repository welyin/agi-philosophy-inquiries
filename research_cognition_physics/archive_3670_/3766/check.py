"""Reconstruct historical pre-2019 SI cross-checks; see protocol.md."""
import argparse
import json
from math import expm1, hypot, pi, sqrt
from pathlib import Path

BASE = Path(__file__).resolve().parent


def load(name):
    return json.loads((BASE / name).read_text(encoding="utf-8-sig"))


def uncertainty(components):
    """Fractional log contributions. No covariance given: sharp possible SD range."""
    total = sum(components)
    return {"rss_ppm": 1e6 * hypot(*components),
            "covariance_range_ppm": [1e6 * max(0, 2 * max(components) - total), 1e6 * total]}


def calculate(data):
    a, c, demo = data["eccs"], data["calibrators"], data["counterexample"]
    rk, urk = c["RK_ohm"]
    hb, uhb = c["h_balance_1e34_Js"]
    na, una = c["NA_sphere_1e23_per_mol"]
    mh, umh = c["molar_h_1e10_Js_per_mol"]
    ai, uai = c["alpha_inverse"]
    old = a["old_ohm_normalizer"]
    r0 = 4e-7 * pi * c["c_m_per_s"] * ai / 2
    hx = 10 * mh / na  # units of 1e-34 J s
    m = hx / hb
    k = rk / r0
    j = sqrt(m / k)
    published = 1 + a["aggregate_offset_ppm"] * 1e-6
    prediction = j * old / r0
    transfer = published / prediction
    qmt_with_d = published * rk / old
    ppm = lambda val: round(1e6 * (val - 1), 9)
    common = [umh/mh, una/na, uhb/hb, urk/rk, uai/ai]
    # pred = old * sqrt(molar_h / (NA * hb * rk * r0)).
    prediction_terms = [v/2 for v in common]
    u_obs = a["aggregate_u_ppm"] * 1e-6 / published
    charge_scale = a["run_I_program_count"] * 1.602e-19
    beta = demo["relative_slow_capacitance_ppm"] * 1e-6
    def measure(f):
        x = f / demo["relaxation_Hz"]
        return 1 + beta/(1+x*x), beta*x/(1+x*x)
    ca, _ = measure(a["bridge_Hz"])
    cp, _ = measure(a["pump_hz_effective"])
    cturn, loss = measure(demo["relaxation_Hz"])
    ratio = ca / cp
    response_time = 1/(2*pi*demo["relaxation_Hz"]*(1 + beta))
    ramp = demo["example_ramp_s"]
    wait = demo["example_plateau_s"]
    # A uniform average starts at the end of the ramp; allow opposite lags
    # at the two endpoints and any bounded earlier continuous charging slope.
    lag = 2*beta*response_time**2/(ramp*wait)*(-expm1(-wait/response_time))
    l = demo["trial_lambda"]
    assert abs((l**2 * l**-2) - 1) < 1e-14
    assert abs((l * (1/l)) - 1) < 1e-14
    assert abs((published * r0 / old)*k - qmt_with_d) < 1e-14
    assert abs(transfer*ratio * (1/ratio) - transfer) < 1e-14
    assert abs(transfer * prediction - published) < 1e-14
    assert abs(published-prediction) < .2 * a["aggregate_u_ppm"] * 1e-6
    return {"unit_check_only":{"run_I_nominal_pC":charge_scale*1e12,
                "run_I_C_at_approx_10V_pF":charge_scale/a["voltage_approx_V90"]*1e12},
            "pre2019":{"sphere_h_1e34_Js":hx,"recoil_h_over_e2_ohm":r0,
                "mechanical_j2k_offset_ppm":ppm(m),"hall_k_offset_ppm":ppm(k),
                "inferred_j_offset_ppm":ppm(j),"inferred_j_uncertainty":uncertainty(prediction_terms)},
            "holdout":{"ECCS_conditional_prediction_ppm":ppm(prediction),
                "prediction_uncertainty":uncertainty(prediction_terms),
                "ECCS_observed_ppm":a["aggregate_offset_ppm"],
                "observed_minus_predicted_ppm":(published-prediction)*1e6,
                "effective_pump_times_d_minus_one_ppm":ppm(transfer),
                "transfer_uncertainty":uncertainty([u_obs, *prediction_terms]),
                "triangle_times_d_minus_one_ppm":ppm(qmt_with_d),
                "triangle_uncertainty":uncertainty([u_obs, urk/rk])},
            "passive_example":{"sine_C_high_over_low_minus_one_ppm":ppm(ratio),
                "ac_over_settled_dc_minus_one_ppm":ppm(ca/(1+beta)),
                "ramp_plateau_voltage_relative_bias_bound_ppm":lag*1e6,
                "compensating_pump_factor_minus_one_ppm":ppm(1/ratio),
                "corner_loss_tangent_ppm":1e6 * loss / cturn,
                "max_half_width_ppm_per_model_for_disjoint_corner_bands":.5e6 * loss / cturn,
                "relaxation_time_s":1/(2*pi*demo["relaxation_Hz"])}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(load("inputs.json"))
    if args.check:
        assert result == load("results.json")
        print("3766 main check passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
