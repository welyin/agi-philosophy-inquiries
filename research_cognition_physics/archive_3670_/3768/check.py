"""Cross-mode current, return charge and two 22-pulse models; no digitized figures."""
import argparse
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent


def read(name):
    return json.loads((BASE / name).read_text(encoding="utf-8-sig"))


def outside(mean, sigma, cut):
    """P(X >= cut or X <= -cut); erfc retains both tails."""
    scale = math.sqrt(2) * sigma
    return (math.erfc((cut-mean)/scale)+math.erfc((cut+mean)/scale))/2


def block_law(n, probs, sigmas, cut, memory, common_noise=False):
    rows = []
    if memory:
        for i, p in enumerate(probs):
            counts = [0, 0, 0]
            counts[i] = n
            rows.append((counts, p))
    else:
        for zeros in range(n+1):
            for twos in range(n-zeros+1):
                ones = n-zeros-twos
                weight = (math.comb(n, zeros) * math.comb(n-zeros, twos)
                          * probs[0]**zeros * probs[1]**ones * probs[2]**twos)
                rows.append(([zeros, ones, twos], weight))
    raw_tail, read_tail, first, second = [], [], [], []
    for counts, p in rows:
        offset = counts[2]-counts[0]
        if common_noise:
            sigma = sum(num*s for num, s in zip(counts, sigmas))
        else:
            sigma = math.sqrt(sum(num*s**2 for num, s in zip(counts, sigmas)))
        raw_tail.append(p * (abs(offset) >= cut))
        read_tail.append(p * outside(offset, sigma, cut))
        first.append(p*offset)
        second.append(p*offset**2)
    assert math.isclose(math.fsum(p for _, p in rows), 1, abs_tol=1e-12)
    drift = math.fsum(first)
    return {"mean_arrivals":n+drift,"variance_e2":math.fsum(second)-drift**2,
            "true_tail":math.fsum(raw_tail),"read_tail":math.fsum(read_tail)}


def calculate(d):
    e = d["e_C"]
    a, m = d["experiment"], d["models"]
    n = a["group"]
    f_dc = 1/(2*a["T_ns"]*1e-9+a["dc_wait_us"]*1e-6)
    f_count = 1/(2*a["T_ns"]*1e-9+a["count_wait_ms"]*1e-3)
    current_scale = e*f_dc*1e15
    pc, uc = a["mean_count"]
    pd, ud = a["mean_dc"]
    base, high = pc*current_scale, pd*current_scale
    sigmas = [s/a["sensor_area_pC_per_e"] for s in a["sigma_area_pC"][:3]]
    args = n, m["p0_p1_p2"], sigmas, m["deviation_threshold_e"]
    independent = block_law(*args, memory=False)
    grouped = block_law(*args, memory=True)
    noise = block_law(*args, memory=False, common_noise=True)
    assert math.isclose(independent["mean_arrivals"],n*pc,abs_tol=1e-12)
    assert math.isclose(grouped["variance_e2"],n*independent["variance_e2"],rel_tol=1e-12)
    blocks = math.ceil(math.log1p(-m["planned_detection_probability"])/math.log1p(-grouped["read_tail"]))
    chance = lambda p, k: -math.expm1(k*math.log1p(-p))
    alpha = 1-m["planned_detection_probability"]
    background_ceiling = -math.expm1(math.log1p(-alpha)/blocks)
    blank_blocks = math.ceil(math.log(alpha)/math.log1p(-background_ceiling))
    cap = a["charging_C_est_fF"]*1e-15
    delta_energy = (grouped["variance_e2"]-independent["variance_e2"])*e**2/(2*cap)
    return {"current":{"dc_Hz":f_dc,"count_Hz":f_count,"rate_ratio":f_dc/f_count,
                "count_pred_fA":base,"count_95_half_fA":uc*current_scale,
                "heldout_dc_fA":high,"heldout_95_half_fA":ud*current_scale,
                "difference_dc_minus_count_fA":high-base,
                "rss95_assuming_independent_normal_fA":math.hypot(uc,ud)*current_scale,
                "two_interval_difference_fA":[(pd-ud-pc-uc)*current_scale,(pd+ud-pc+uc)*current_scale],
                "slow_gross_current_aA_excluding_reset":e*pc*f_count*1e18},
            "collector":{"first50_back_V_geometry_mV":a["first_window"]*e/cap*1e3,
                "after22_nominal_back_mV":n*e/cap*1e3,
                "max44_back_mV":2*n*e/cap*1e3,"block_wait_s_excluding_reset":n/f_count,
                "conditional_mean_reset_energy_difference_J":delta_energy,
                "conditional_mean_reset_energy_difference_meV":delta_energy/e*1e3},
            "block":{"iid":independent,"reset_memory":grouped,"iid_charges_common_sensor_drift":noise,
                "single_pulse_midpoint_two_sided_error_n1":math.erfc(.5/(math.sqrt(2)*sigmas[1])),
                "blocks":blocks,"P_trigger_iid_over_blocks":chance(independent["read_tail"],blocks),
                "P_trigger_memory_over_blocks":chance(grouped["read_tail"],blocks),
                "P_trigger_memory_at_200":chance(grouped["read_tail"],a["resets_per_bin"]),
                "total_background_tail_per_block_for_5pct_family_risk":background_ceiling,
                "zero_event_blanks_to_bound_background_at_95pct":blank_blocks,
                "blank_hours_excluding_reset":blank_blocks*n/f_count/3600,
                "capture_hours_excluding_reset":blocks*n/f_count/3600}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    ns = parser.parse_args()
    result = calculate(read("inputs.json"))
    if ns.check:
        archived = read("results.json")
        def check(a, b):
            if isinstance(a, dict):
                return a.keys() == b.keys() and all(check(v,b[k]) for k,v in a.items())
            if isinstance(a, list):
                return len(a)==len(b) and all(check(x,y) for x,y in zip(a,b))
            return math.isclose(a,b,rel_tol=2e-13,abs_tol=1e-36)
        assert check(result,archived)
        print("3768 main check passed")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))
