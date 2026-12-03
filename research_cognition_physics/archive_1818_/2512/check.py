"""Temperature-conditioned torque, pressure-slope normalization and equal-power protocols."""
import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def pressure_equivalent(p_lo, p_hi, y_lo, y_hi):
    return (p_hi*y_lo-p_lo*y_hi)/(y_hi-y_lo)


def calculate(inputs):
    em = inputs["EM4mm"]
    t1,t2 = em["measured_mean_temperature_K_before_after"]
    temperature_ratio = t2/t1
    radiative_ratio = temperature_ratio**3
    pressure_ratio = temperature_ratio**4
    reported_upper = em["zero_pressure_intercept_absolute_ratio_strict_upper"]
    present_radius = (radiative_ratio-reported_upper)/(1+radiative_ratio)
    constant_gain_choice = (1+reported_upper)/(1+radiative_ratio)
    signed_corrections = [1-constant_gain_choice,reported_upper-radiative_ratio*constant_gain_choice]
    assert abs(signed_corrections[0]+signed_corrections[1]) < 1e-14
    assert abs(signed_corrections[0]-present_radius) < 1e-14

    p_lo,p_hi = inputs["example_pressure_pair_Pa"]
    assert inputs["gas_pressure_range_approx_Pa"][0] <= p_lo < p_hi <= inputs["gas_pressure_range_approx_Pa"][1]
    # Synthetic gains and pressure equivalent used only to verify the algebra.
    ref_pressure = 2.4e-5
    inferred = []
    for gain,t in [(0.35,t1),(2.1,t2)]:
        slope = gain/t
        const = slope*ref_pressure*(t/t1)**4
        inferred.append(pressure_equivalent(p_lo,p_hi,slope*p_lo+const,slope*p_hi+const))
    assert abs(inferred[1]/inferred[0]-pressure_ratio)<1e-13
    gamma = em["radiometric_correction_gamma_R_overall_fit"]
    slopes = [gamma/(4*t) for t in [t1,t2]]

    tn = inputs["TN2mm"]
    a,da = tn["heating_A_mW_alternating"]
    h,dh = tn["heating_B_mW_continuous_per_heater"]
    b,db = tn["heating_B_mW_alternating"]
    patterns = [[[a,0],[0,a]],[[h+b,h],[h,h+b]]]
    totals = [[sum(step) for step in states] for states in patterns]
    odd = [((east1-west1)-(east2-west2))/2 for ((east1,west1),(east2,west2)) in patterns]
    assert totals[0] == totals[1] and odd == [a,b]
    return {
        "temperature_ratio":temperature_ratio,"radiation_only_intercept_ratio":radiative_ratio,
        "radiation_only_pressure_equivalent_ratio":pressure_ratio,
        "nominal_pressure_slope_ratio":1/temperature_ratio,
        "pressure_slope_max_ratio_to_mimic_reported_intercept":reported_upper/pressure_ratio,
        "temperature_adjusted_slope_max_ratio_to_mimic":reported_upper/radiative_ratio,
        "max_fractional_gain_error_per_run_below_which_scale_alone_fails":(radiative_ratio-reported_upper)/(radiative_ratio+reported_upper),
        "equal_gain_minimax_extra_term_relative_to_abs_first_intercept_strict_lower":present_radius,
        "minimax_witness_for_limiting_ratio_half":signed_corrections,
        "gamma_R_fit_based_slopes_per_K":slopes,
        "predicted_increment_normalized_torque_Pa_per_K_for_example_pressures":[s*(p_hi-p_lo) for s in slopes],
        "TN_compatible_power_intervals_mW":[[a-da,a+da],[2*h+b-2*dh-db,2*h+b+2*dh+db]],
        "TN_two_heater_positions_by_half_period_mW":patterns,"TN_common_total_mW":totals,
        "TN_odd_drive_amplitudes_mW":odd,"TN_odd_drive_ratio_interval_receipt_errors":[(a-da)/(b+db),(a+da)/(b-db)]
    }


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    if isinstance(x,float):
        return float(format(x,".12g"))
    return x


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    settings=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    payload=(json.dumps(rounded(calculate(settings)),indent=2)+"\n").encode()
    output=HERE/"results.json"
    if args.check:
        assert output.read_bytes()==payload
    else:
        output.write_bytes(payload)
    print("2512",hashlib.sha256(payload).hexdigest()[:12])
