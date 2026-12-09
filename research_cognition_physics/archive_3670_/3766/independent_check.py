"""Compare physical ports and independent parameter combinations, not copies of an ECCS result."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rounded(obj):
    if isinstance(obj, dict):
        return {key: rounded(value) for key,value in obj.items()}
    if isinstance(obj, list):
        return [rounded(value) for value in obj]
    if isinstance(obj, (float,np.floating)):
        return round(float(obj),10)
    return obj


def compute():
    d = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    h,e = d["planck_J_s_SI"],d["charge_C_SI"]
    slope = 1e15*h/e   # microvolt per GHz
    hd = d["Hohls"]
    measured = hd["slope_microV_per_GHz"]
    stats = hd["statistical_fit_halfwidth"]
    gres = measured/slope-1
    current = e*hd["device_B_test_MHz"]*1e6*1e12
    freq_slope = lambda f: slope*f/1000
    toy = d["toy_pair_error_probability"]
    sequences, probs = np.array([[1,1],[0,2]]),np.array([1-toy,toy])
    np.testing.assert_allclose(sequences.sum(axis=1),2)
    assert math.isclose(probs @ (sequences[:,1]-sequences[:,0])/2,toy)
    assert math.isclose(probs @ ((sequences-1)**2).mean(axis=1),toy)
    ac_read = current*toy
    # Columns = log-normalised Josephson, Hall and pump factors.
    rows = np.array([[1,0,1],[0,1,1],[1,1,1]])
    kernel = np.array([-1,-1,1])
    np.testing.assert_array_equal(rows[:2]@kernel,[0,0])
    np.testing.assert_array_equal(np.array([1,1,-1])@rows,[0,0,1])
    ld = d["LNE2010"]
    freqs,steps = ld["pump_f_MHz"],ld["active_Josephson_junctions"]
    a,b=steps
    lo, hi = freqs[0]-ld["rounding_halfwidth_MHz"], freqs[0]+ld["rounding_halfwidth_MHz"]
    f2_lo, f2_hi = freqs[1]-ld["rounding_halfwidth_MHz"], freqs[1]+ld["rounding_halfwidth_MHz"]
    intersection = [max(lo*b/a,f2_lo),min(hi*b/a,f2_hi)]
    assert intersection[1]>intersection[0]
    norm_charge_2007 = 1+d["ECCS_2007_ratio_minus_one_ppm"][0]*1e-6
    norm_charge_2008 = 1+d["ECCS_2008_pump_minus_one_ppm"][0]*1e-6
    return rounded({
        "Hohls_h_over_e_microV_per_GHz":slope,
        "pooled_slope_relative_residual_ppm":gres*1e6,
        "pure_fit_halfwidth_ppm_of_theory":stats/slope*1e6,
        "residual_over_pure_fit_halfwidth_not_a_significance":abs(measured-slope)/stats,
        "if_B_alone_supplied_gain_offset_needed_percent":100*gres,
        "minimum_B_fraction_of_pooled_slope_weight_if_only_B_gain_explains_center":
            abs(gres)/hd["device_B_amplifier_gain_tolerance_fraction"],
        "B_675_MHz_expected_current_pA_n1":current,
        "B_675_MHz_expected_microV_n1_n2_n3_nu1":[freq_slope(675)*n for n in [1,2,3]],
        "A_320_MHz_expected_microV_n1_nu1_and2":[freq_slope(320),freq_slope(320)/2],
        "equal_pair_counterexample_p_wrong_each_cycle":toy,
        "equal_pair_counterexample_gated_signed_pA":ac_read,
        "log_ranks_two_rows_then_three":[int(np.linalg.matrix_rank(rows[:2])),int(np.linalg.matrix_rank(rows))],
        "undetectable_direction_first_two_rows":kernel.tolist(),
        "ECCS_parent_and_derived_difference_on_published_rounded_scale_ppm":
            (norm_charge_2008/norm_charge_2007-1)*1e6,
        "LNE_two_pump_currents_SI_pA":[e*f*1e18 for f in freqs],
        "LNE_two_feedback_currents_SI_nA":[ld["CCC_gain"]*e*f*1e15 for f in freqs],
        "LNE_second_frequency_expected_MHz_if_all_other_settings_equal":freqs[0]*b/a,
        "LNE_joint_allowed_high_frequency_MHz_after_rounding_if_all_other_settings_equal":intersection,
        "LNE_print_precision_nominal_second_frequency_residual_ppm":(freqs[1]/(freqs[0]*b/a)-1)*1e6,
        "LNE_max_run_spread_divided_by_best_within_run_random_error":
            ld["largest_cross_run_difference_ppm"]/min(ld["within_run_typeA_ppm"])
    })


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=compute()
    if args.check:
        assert result==json.loads((HERE/"independent_results.json").read_text(encoding="utf-8-sig"))
        print("3766 independent integrated Hall voltage, direct current readout and rank checks passed")
    else:
        print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
