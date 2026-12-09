"""Check the published drive and mechanical frequencies and sharp local spin-deposition bounds."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def distribution(lo, hi, mean):
    return [(lo, (hi - mean) / (hi - lo)), (hi, (mean - lo) / (hi - lo))]


def certificate(dist):
    moments = [sum(p*z**k for z, p in dist) for k in range(4)]
    deposits = [left - right for left, right in zip(moments, moments[1:])]
    return moments, deposits


def check(cfg):
    body = cfg["body_heat_freq_Hz"] + cfg["field_freq_Hz"]
    caption = 2 * cfg["fig3b_caption_current_freq_Hz"] + cfg["field_freq_Hz"]
    assert body == cfg["body_mechanical_line_Hz"] == caption
    predictions = []
    for direction, heat, field, path, reported in cfg["direction_controls"]:
        candidate = "detected" if direction == "perpendicular" and heat and field and path else "not_resolved"
        predictions.append(candidate == reported)
    assert all(predictions)
    # Transfer only the observed connectivity dependence to the distinct 300-um beams.
    trained_switch = [cfg["direction_controls"][i][-1] for i in (0,4)]
    assert trained_switch == cfg["length_holdout_trench_open_blocked"]
    a, b = map(Fraction, cfg["model_support"])
    m1 = Fraction(cfg["normalized_surviving_after_one"])
    m2 = Fraction(cfg["normalized_surviving_after_two"])
    assert a < m1 < b and m1*m1 < m2 < (a+b)*m1-a*b
    t_left = (m2-a*m1)/(m1-a)
    t_right = (b*m1-m2)/(b-m1)
    lower_m3 = a*m2 + (m2-a*m1)**2/(m1-a)
    upper_m3 = b*m2 - (b*m1-m2)**2/(b-m1)
    fixtures = [distribution(t_right,b,m1), distribution(a,t_left,m1)]
    candidates = []
    for dist, expect in zip(fixtures, (upper_m3,lower_m3)):
        ms, deposits = certificate(dist)
        assert ms == [1,m1,m2,expect]
        assert sum(deposits) + ms[-1] == 1
        candidates.append({"weights_by_survival": [[str(z),str(p)] for z,p in dist],
                           "deposits": list(map(str,deposits)), "exits": str(ms[-1])})
    lo, hi = m2-upper_m3, m2-lower_m3
    return {"body_frequency_Hz":body, "caption_frequency_Hz":caption,
            "caption_minus_reported_line_Hz":caption-body,
            "implied_current_frequency_from_body_Hz": cfg["body_heat_freq_Hz"]/2,
            "reported_orientation_switch_presence":predictions,
            "longer_beam_qualitative_holdout": trained_switch,
            "controls_note":"qualitative selection and reported nulls; no fitted phase, traces or confidence level",
            "conditional_force_estimate_over_stated_threshold":round(cfg["force_estimate_300uA_N"]/cfg["quoted_minimum_force_N"],6),
            "possible_third_segment_deposit_normalized": [str(lo), str(hi)],
            "upper_over_lower":str(hi/lo),
            "maximum_equal_error_halfwidth_to_separate_extremes":str((hi-lo)/2),
            "two_equal_heat_equal_spin_candidates":candidates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    result = check(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    if opts.check:
        assert result == json.loads((HERE/"results.json").read_text(encoding="utf-8"))
        print("3902 exact bounds, realizing profiles, and experimental controls pass")
    else:
        print(json.dumps(result,indent=2,ensure_ascii=False))
