"""Exact probabilities for local post-window transcription onto paid thermal loads."""
import argparse
import json
import math
from fractions import Fraction as F
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BITS = tuple(product(range(2), repeat=2))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fifth_root_interval(places):
    scale = 10 ** places
    lo, hi = 0, scale
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if 256 * mid ** 5 <= scale ** 5:
            lo = mid
        else:
            hi = mid
    return F(lo, scale), F(hi, scale)


def high_load(z, p):
    b2, s = z / (3 + z), z / (1 + z)
    return b2 + (1 - b2) * (1 - p) * s


def pulse(x, j, k, span, last):
    if not x:
        return j, k
    tick = k + span * (2 * j - 1)
    if 0 <= tick <= last:
        return 1 - j, tick
    return j, k


def diag(i, c):
    return F(1, 4) + (-1 if i[0] == i[1] else 1) * c * c


def moments(c, r, control, *, shared=False):
    span, ready, last, tick = control
    gap = span * tick
    joint = {key: F(0) for key in BITS}
    w1, w2, ww = F(0), F(0), F(0)
    for x in BITS:
        for j in BITS:
            if shared:
                weight = (r if j[0] else 1-r) if j[0] == j[1] else F(0)
            else:
                weight = math.prod(r if bit else 1-r for bit in j)
            prob = diag(x, c) * weight
            yk = [pulse(a, b, ready, span, last) for a, b in zip(x, j)]
            y = tuple(out[0] for out in yk)
            charge = [gap*(a-b) for a, b in zip(y, j)]
            assert all(y[i] == (x[i]^j[i]) for i in range(2))
            assert all(charge[i] == tick*(ready-yk[i][1]) for i in range(2))
            joint[y] += prob
            w1 += prob*charge[0]
            w2 += prob*charge[1]
            ww += prob*charge[0]*charge[1]
    assert sum(joint.values()) == 1
    factor = F(1) if shared else (1-2*r)**2
    assert joint[0, 0]+joint[1, 1] == F(1, 2)-2*factor*c*c
    assert w1 == w2 == gap*(F(1, 2)-r)
    if not shared:
        assert ww-w1*w2 == -gap**2*factor*c*c
    return [float(joint[i]) for i in BITS]


def evaluate(cfg):
    old = read_json(ROOT / cfg["dirac_result"])
    thermal = read_json(ROOT / cfg["thermal_result"])
    window = read_json(ROOT / cfg["regional_window_result"])
    ladder = read_json(ROOT / cfg["ladder_inputs"])
    assert old["round"] == 1230 and old["status"] == "PASS"
    assert window["round"] == 1233 and window["status"] == "PASS"
    assert thermal["round"] == 2787
    assert cfg["independent_preparations"] and cfg["post_window_attachment"]
    span, ready, last = (cfg[key] for key in
        ("ticks_per_high_gap", "ready_ladder_tick", "maximum_ladder_tick"))
    tick = F(cfg["tick_energy"])
    assert (ready, last, tick) == (ladder["initial_cell"], ladder["highest_cell"],
                                   F(str(ladder["cell_rest_unit"])))
    control = span, ready, last, tick
    for x, j, k in product(range(2), range(2), range(last+1)):
        y, l = pulse(x, j, k, span, last)
        assert pulse(x, y, l, span, last) == (j, k)
        assert span*j + k == span*y + l
    assert sorted(pulse(1, j, ready, span, last)[1] for j in range(2)) == [18, 34]
    menus = old["groups"]["continuum_kernel_and_independent_geometry"]["menus"]
    assert [m["area_nominal"] for m in menus] == [0.04, 0.16]
    intervals = [(F(m["exact_c_lower"]), F(m["exact_c_upper"])) for m in menus]
    old_eps = F(cfg["old_event_error_upper"])
    old_clock_bound = max(F(str(g["any_event_probability_error"])) for g in old["groups"].values()
                          if "any_event_probability_error" in g)
    assert old_clock_bound <= old_eps
    old_delta = F(cfg["original_pulse_width_old_time_units"])
    latch_duration = F(cfg["latch_duration_old_time_units"])
    latch_error = latch_duration * 2 * F(15, 16) * F(22, 7) / old_delta
    assert latch_error < F(cfg["one_endpoint_total_error_upper"])/100
    cov_eps = F(str(old["groups"]["actual_finite_information_response"]["actual_covariance_error_upper"]))
    c_diff = intervals[1][0]**2 - intervals[0][1]**2
    parity_min, cov_min = 2*c_diff-4*old_eps, c_diff-2*cov_eps
    assert parity_min > 0 and cov_min > 0

    z = fifth_root_interval(cfg["root_interval_decimal_places"])
    gap = tick * span
    cases, scales = {}, {}
    for name, p_text in cfg["thermal_histories"].items():
        p = F(p_text)
        rlo, rhi = [high_load(root, p) for root in z]
        assert 0 < rlo <= rhi < F(1, 2)
        r = (rlo+rhi)/2
        assert abs(float(r)-thermal["cases"][name]["unconditional_upper_excitation"]) < 1e-10
        flo, fhi = (1-2*rhi)**2, (1-2*rlo)**2
        scales[name] = (flo, fhi)
        endpoint_tables = []
        for m, pair in zip(menus, intervals):
            tables = [moments(c, r, control) for c in pair]
            for c in pair:
                moments(c, r, control, shared=True)
            endpoint_tables.append({"area": m["area_nominal"], "at_c_bounds": tables})
        cases[name] = {
            "resulting_high_excitation": float(r), "attenuation": float((flo+fhi)/2),
            "ideal_single_site_mean_paid": float(gap*(F(1, 2)-r)),
            "old_pointer_included_agreement_area_contrast_lower": float(flo*parity_min),
            "old_pointer_included_paid_covariance_area_contrast_lower": float(gap**2*flo*cov_min),
            "ideal_source_at_r_midpoint_distributions_00_01_10_11": endpoint_tables
        }
    md, ht = scales["matched"], scales["positive_temperature_hot"]
    slope = ht[0]-md[1]
    eps = F(cfg["one_endpoint_total_error_upper"])
    history_gap = slope*parity_min
    surviving = history_gap - 8*eps
    physical_gap = gap**2*slope*cov_min
    # For a two-endpoint event d_TV <= 2eps. W in [-gap,gap];
    # both the same-shot product and each of its two marginal factors can drift.
    robust_physical_gap = physical_gap-32*eps*gap**2
    assert surviving > F(58, 10**14)
    assert robust_physical_gap > F(1, 10**13)
    return {
        "round": 2791, "status": "PASS", "source_rounds": [1230, 1233, 2787, 2789],
        "nominal_area": [m["area_nominal"] for m in menus],
        "source_agreement_area_contrast_lower": float(parity_min),
        "source_covariance_area_contrast_lower": float(cov_min),
        "per_old_event_allowance": float(old_eps),
        "per_new_local_transcription_allowance": float(eps),
        "two_station_latch_drift_upper_included_in_allowance": float(latch_error),
        "max_signed_charge_per_station": float(gap),
        "cases": cases,
        "history_effect_on_agreement_area_contrast_lower": float(history_gap),
        "readout_included_history_effect_lower": float(surviving),
        "history_effect_on_paid_covariance_area_contrast_lower": float(physical_gap),
        "generic_readout_included_covariance_lower": float(robust_physical_gap),
        "history_contrast_factor_ratio_lower": float(ht[0]/md[1]),
        "shared_mask_history_effect": 0,
        "hoeffding_trials_per_setting_sufficient": math.ceil(32*math.log(8/cfg["confidence_error"])/float(surviving)**2)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = ROOT / "results.json"
    result = evaluate(read_json(ROOT / "inputs.json"))
    if args.check:
        assert read_json(out) == result
    else:
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("2791 PASS", result["readout_included_history_effect_lower"])


if __name__ == "__main__":
    main()
