"""Independent bounded-score audit using Bennett inversion and a sparse control."""

import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read(round_id):
    source, = ROOT.parents[1].glob(f"archive_*/{round_id}/results.json")
    return json.loads(source.read_text(encoding="utf-8-sig"))


def h(u):
    if u < .02:
        return sum((-1.0) ** k * u ** k / (k * (k - 1)) for k in range(2, 16))
    return (1 + u) * math.log1p(u) - u


def confidence_width(rate, variance, max_deviation, samples):
    log_budget = math.log(2 / rate)
    lo, hi = 0., 2 * max_deviation
    for _ in range(80):
        x = (lo + hi) / 2
        exponent = samples * variance * h(max_deviation * x / variance) / max_deviation ** 2
        if exponent < log_budget:
            lo = x
        else:
            hi = x
    return hi


def clipped_bias_bound(exposure, clip, mean_abs, variance_ratio=1):
    # Bernstein inside each station would also suffice. The centered contribution
    # of one pion to X has absolute size <=2/M even in a signed channel.
    variance = 1.05 * variance_ratio / exposure
    jump = 2 / exposure
    gap = clip - mean_abs
    bad = min(1., 2 * math.exp(-variance * h(jump * gap / variance) / jump ** 2))
    return math.sqrt(variance * bad)


def correlated_loss_example(prob_bad):
    # Independent rare + tickets; A censors the largest counts within each run.
    # Aggregate Poisson probabilities approximate Bernoulli trials within
    # n p^2 < 7e-22 for the chosen rate. All original trials are counted.
    exposure, mu, maximum = 1000, .25, 600
    lam = exposure * mu
    p = math.exp(-lam)
    masses = [p]
    for k in range(1, 900):
        p *= lam / k
        masses.append(p)
    unmasked = sum(min(k, maximum) / exposure * a for k, a in enumerate(masses))
    hidden, remaining = 0., prob_bad
    for k in range(len(masses) - 1, -1, -1):
        portion = min(remaining, masses[k])
        hidden += portion * min(k, maximum) / exposure
        remaining -= portion
    assert remaining < 1e-13 and abs(unmasked - mu) < 1e-13
    assert mu * prob_bad < hidden <= maximum / exposure * prob_bad
    return {"independent_gate_bias": mu * prob_bad, "high_count_correlated_gate_bias": hidden,
            "all_run_absolute_bound": maximum / exposure * prob_bad}


def one_history(old, p_stations, old_stat, rate, d, trials, exposure, cap, mu_abs,
                corrupt=0., variance_ratio=1.):
    systematic = old["halfwidth"] - old_stat
    contrast = old["gain"] * (p_stations[1] - p_stations[0])
    clip_bias = clipped_bias_bound(exposure, cap, mu_abs, variance_ratio)

    def widths(failure):
        v = (1.05 * variance_ratio / exposure + mu_abs ** 2 * failure
             + (cap + mu_abs) ** 2 * corrupt)
        bias = clip_bias + cap * failure + 2 * cap * corrupt
        bounded_range = min(2 * cap, cap + mu_abs + bias)
        stat = confidence_width(rate, v, bounded_range, trials)
        total = systematic + bias + stat
        return stat, total, contrast - 4 * total

    lo, hi = 0., .01
    for _ in range(65):
        mid = (lo + hi) / 2
        if widths(mid)[2] > 0:
            lo = mid
        else:
            hi = mid
    stat, total, gap = widths(d)
    assert abs(widths(lo)[2]) < 1e-12 and gap > 0
    return {"systematic_per_station": systematic, "per_station_Bennett_deviation": stat,
            "per_station_complete_halfwidth": total, "contrast_above_flat_band": gap,
            "critical_combined_loss_for_this_certificate": lo}


def run():
    old, geom = read(2854), read(2845)
    d = geom["simultaneous_failure_probability"]
    trials, exposure, cap, bound = 40000, 1000., .6, .3
    all_conf = {}
    for target in [.00025, .000125]:
        all_conf[str(target)] = {
            item: one_history(row, old["normal_muon_survival"], old["statistical_halfwidth_per_wall"],
                              target, d, trials, exposure, cap, bound)
            for item, row in old["signed_thermal_records"].items()}
    actual_communications = {
        item: one_history(row, old["normal_muon_survival"], old["statistical_halfwidth_per_wall"],
                          .00025, d + .0001, trials, exposure, cap, bound,
                          corrupt=.000001, variance_ratio=1 / .999)
        for item, row in old["signed_thermal_records"].items()}
    # At very low exposure one positive event saturates the cap. Use the actual
    # Bernoulli distribution with n=10^18 and a=10^-20 (M=.01) for this control.
    weak = old["signed_thermal_records"]["matched"]["gain"]
    tiny_scores = [-cap * math.expm1(10 ** 18 * math.log1p(-1e-20 * weak * p))
                   for p in old["normal_muon_survival"]]
    tiny_contrast = tiny_scores[1] - tiny_scores[0]
    assert 0 < tiny_contrast < 0.0003
    return {"exposure_per_preparation": exposure, "preparations_each_inventory_and_history": trials,
            "joint_geometry_miss_ideal_case": d, "mean_clip_bias_upper": clipped_bias_bound(exposure, cap, bound),
            "confidence_by_station_failure": all_conf, "with_loss_corruption_and_exposure_error": actual_communications,
            "correlated_geometry_example": correlated_loss_example(d),
            "sparse_positive_only_exposure": .01, "sparse_clipped_contrast": tiny_contrast,
            "incidents_per_station_all_repetitions": 10 ** 26 * trials,
            "incidents_all_two_stations_two_histories_two_inventories": 8 * 10 ** 26 * trials}


def compare(old, result):
    if isinstance(result, dict):
        assert old.keys() == result.keys()
        for key in result:
            compare(old[key], result[key])
    else:
        assert math.isclose(old, result, rel_tol=1e-11, abs_tol=1e-15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    results = run()
    output = ROOT / "independent_results.json"
    if parser.parse_args().write:
        output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    else:
        compare(json.loads(output.read_text(encoding="utf-8")), results)
    print("2855 independent: bounded joint records, failure budgets and sparse counterexample verified")
