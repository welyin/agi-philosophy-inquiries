"""Paired-atom Bragg channels with calibrated detunings and finite-duration pulses."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def form(x):
    if x == 0:
        return 1.0
    return 2 * math.atan(x / 2) / x


def decreasing_inverse(fn, value, lo, hi):
    assert fn(lo) >= value >= fn(hi)
    for _ in range(70):
        mid = (lo + hi) / 2
        if fn(mid) >= value:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def gamma(detunings):
    up, down = detunings
    return 2 * up * down / (up**2 + down**2)


def calculate(p):
    a, b, methods = (p[key] for key in
                     ("spin_and_density_2012", "density_2013", "methods_author_thesis"))
    xa = a["q_over_kF"] / a["inverse_kFa_bec"]
    xb = b["q_over_kF"] / b["inverse_kFa_bec"][0]
    xt = methods["q_over_kF"] / methods["inverse_kFa_bec"]
    ga, gb = form(xa), form(xb)
    nodes, weights = np.polynomial.legendre.leggauss(96)
    for x in (xa, xb, 0):
        radii = (1 + nodes) * 20
        numeric = 20 * np.dot(weights, np.exp(-radii) * np.sinc(x * radii / (2 * np.pi)))
        assert abs(numeric - form(x)) < 1e-12
    density_mix, spin_mix = map(gamma, (a["bragg_density_detunings_MHz"], a["bragg_spin_detunings_MHz"]))
    assert spin_mix == -1
    parallel, ep = a["bec_parallel"]
    cross, ec = a["bec_cross"]
    density, ed = b["bec_density"]
    m = parallel + density_mix * cross
    mmax = parallel + ep + density_mix * (cross + ec)
    ideal = 1 + density_mix * ga
    min_tail = p["high_tail_min_frequency_over_recoil"]
    assert 1 / min_tail < m < mmax < ideal
    p_upper, p_lower = (cross + ec) / ga, (density - ed - 1) / gb
    tol = p["sensitivity_relative_qa"]
    p_upper_wide = (cross + ec) / form(xa * (1 + tol))
    p_lower_wide = (density - ed - 1) / form(xb * (1 - tol))
    assert p_upper < p_lower and p_upper_wide < p_lower_wide
    # Least common width multiplier for interval overlap, allowing optimal density mixing gamma_B=1.
    t = (ga * (density - 1) - gb * cross) / (gb * ec + ga * ed)
    assert abs((cross + t * ec) / ga - (density - t * ed - 1) / gb) < 1e-14
    pair_recoil = a["atomic_recoil_kHz"] / 2
    split = 2 * a["atomic_recoil_kHz"] / xa**2
    line_fraction = lambda cycles: float(np.sinc(cycles) ** 2)
    fwhm_constant = 2 * decreasing_inverse(line_fraction, 0.5, 0, 1)
    pulse = {}
    for kind in ("density", "bec_spin", "unitary_spin"):
        duration = methods[kind + "_pulse_us"]
        pulse[kind] = {"fwhm_kHz": fwhm_constant * 1000 / duration,
                       "response_at_model_binding_offset": line_fraction(split * duration / 1000)}
    unitary_b, unitary_b_err = b["unitary_density"]
    results = {
        "qa_2012_printed_2013_thesis": [xa, xb, xt],
        "gamma_density_spin_2012": [density_mix, spin_mix],
        "isolated_dimer_cross_a_b": [ga, gb],
        "2012_predicted_parallel_cross_spin_density": [1, ga, 1-ga, ideal],
        "2012_reconstructed_spin_density": [parallel - cross, m],
        "2012_cross_displacement_in_published_widths": (ga - cross) / ec,
        "2013_predicted_pure_density_and_observed": [1+gb, density],
        "2012_qa_needed_for_cross_lower_central_upper": [
            decreasing_inverse(form, v, 0, 100) for v in (cross + ec, cross, cross - ec)],
        "same_dimer_fraction_upper_A_lower_B": [p_upper, p_lower],
        "same_fraction_bounds_after_opposing_5pct_qa": [p_upper_wide, p_lower_wide],
        "least_common_reported_width_multiplier_for_common_fraction": t,
        "reconstructed_density_upper_one_width_box_vs_isolated": [mmax, ideal],
        "BEC_pair_recoil_dissociation_threshold_spacing_kHz": [pair_recoil, pair_recoil+split, split],
        "rectangular_pulse": pulse,
        "unitary_cross_from_later_density_using_original_and_revised_qkF": [
            [(unitary_b - 1) * b["q_over_kF"] / z, unitary_b_err * b["q_over_kF"] / z]
            for z in (a["q_over_kF"], methods["q_over_kF"])],
        "unitary_cross_observed": a["unitary_cross"]
    }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    params = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    serialized = json.dumps(calculate(params), indent=2, ensure_ascii=False) + "\n"
    result = HERE / "results.json"
    if args.check:
        assert json.loads(result.read_text(encoding="utf-8")) == json.loads(serialized)
        print("3218 main OK")
    else:
        result.write_text(serialized, encoding="utf-8")


if __name__ == "__main__":
    main()
