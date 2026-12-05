"""Recover the odd phase of two unresolved counterpropagating interferometers."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def fringe(offset, odd, even, plus, minus):
    return (cmath.exp(1j * odd) *
            (plus * cmath.exp(1j * (even + offset)) +
             minus * cmath.exp(-1j * (even + offset))))


def separate(first, quarter):
    return (first - 1j * quarter) / 2, (first + 1j * quarter) / 2


def phasor_from_counts(function):
    # Positive x is independently signed; repeat on common normalised preparations.
    values = [function(x) for x in (0, math.pi / 2, math.pi, 3 * math.pi / 2)]
    return complex((values[0] - values[2]) / 2, (values[3] - values[1]) / 2)


def amplitude_span(even, half_width, offset, contrast_delta):
    lo = even + offset - half_width
    hi = even + offset + half_width
    critical = [j * math.pi / 2 for j in range(math.ceil(2 * lo / math.pi),
                                                math.floor(2 * hi / math.pi) + 1)]
    values = [math.hypot(math.cos(x), contrast_delta * math.sin(x))
              for x in [lo, hi] + critical]
    return [min(values), max(values)]


def compute():
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    obs, task = data["microgravity"], data["protocol"]
    rb_scale, k_scale = obs["scale_rad_per_m_s2"]
    scale_ratio = k_scale / rb_scale
    corrected = [fit + 2 * math.pi * turns - acc - syst
                 for fit, turns, acc, syst in zip(obs["frac_phase_rad"],
                     obs["unwrap_turns"], obs["acc_phase_rad"], obs["systematic_total_rad"])]
    diff = corrected[1] - scale_ratio * corrected[0]
    assert abs(diff - obs["differential_phase_published_rad"]) < .001
    denom = k_scale * obs["effective_projected_g_m_s2"]
    ratio = obs["contrast_minus_over_plus_approx"]
    plus, minus = 1 / (1 + ratio), ratio / (1 + ratio)
    settings = [math.radians(x) for x in task["offsets_deg"]]
    traces = {}
    for index, name in enumerate(obs["species"]):
        even = (obs["even_systematic_phase_rad"][index] +
                task["known_even_laser_baseline_rad"])
        sigma = obs["even_phase_printed_one_sigma_rad"][index]
        model = [fringe(lam, .37, even, plus, minus) for lam in settings]
        # Compute from raw real cosines with two transfer senses and an offset.
        measured = [phasor_from_counts(
            lambda x: .74 + plus * math.cos(x + .37 + even + lam)
                          + minus * math.cos(-x - .37 + even + lam)) for lam in settings]
        assert all(abs(z - target) < 1e-13 for z, target in zip(measured, model))
        forward, reverse = separate(*measured[:2])
        invariant = measured[0] ** 2 + measured[1] ** 2
        assert abs(invariant - 4 * plus * minus * cmath.exp(2j * .37)) < 2e-14
        assert abs(cmath.phase(forward * reverse) / 2 - .37) < 2e-14
        assert abs((measured[0] + measured[1]) / math.sqrt(2) - measured[2]) < 1e-14
        traces[name] = {
            "predicted_normalized_amplitudes_0_90_45": [abs(z) for z in model],
            "amplitude_45_interval_if_only_even_phase_in_printed_plusminus_range":
                amplitude_span(even, sigma, settings[2], plus - minus),
            "absolute_single_setting_asymmetry_mrad_zero_laser_phase":
                1000 * abs(math.atan((plus - minus) * math.tan(even)))}
    # Two stationary ensembles with identical entire normalised mean scans.
    u = math.pi / 3
    h = task["latent_contrast_fraction"]
    m = complex(math.cos(u), h * math.sin(u))
    false_shift = cmath.phase(m)
    w = math.acos(abs(m))
    largest = 0.
    for index in range(201):
        lam = 2 * math.pi * index / 200
        biased = sum(fringe(lam, 0., s * u, plus * (1 + s * h),
                     minus * (1 - s * h)) for s in (-1, 1)) / 2
        unbiased = sum(fringe(lam, false_shift, s * w, plus, minus)
                       for s in (-1, 1)) / 2
        largest = max(largest, abs(biased - unbiased))
    assert largest < 2e-15
    err = task["normalized_complex_fit_error"]
    odd_error = (math.asin(err / plus) + math.asin(err / minus)) / 2
    return {"round":2597,
            "published_table_replay":{
                "scale_ratio":scale_ratio, "odd_plus_even_corrected_phases_rad":corrected,
                "corrected_differential_rad":diff,
                "differential_eta_using_rounded_printed_table":diff / denom,
                "eta_sigma_from_published_total_phase_sigma":obs["differential_sigma_published_rad"] / denom,
                "one_pi_change_K_only_in_eta":math.pi / denom},
            "separate_proposed_scan":{
                "fringe_amplitudes":traces,"two_setting_invariant_modulus":4*plus*minus,
                "single_species_worst_odd_phase_fit_error_rad":odd_error,
                "two_species_worst_eta_fit_error_only":(1+scale_ratio)*odd_error/denom,
                "third_complex_residual_bound_in_normalized_units":(1+math.sqrt(2))*err},
            "unread_mixture_counterexample":{
                "true_odd_phase_case_A":0, "true_odd_phase_case_B":false_shift,
                "magnitude_of_internal_mean":abs(m),"even_phase_magnitude_case_B":w,
                "total_variation_case_A":h, "same_mean_fringe_at_all_offsets":True,
                "registered_bound_for_balanced_weights_rad":math.asin(
                    task["illustrative_TV"]/task["illustrative_min_visibility"])}}


def canonical(obj):
    if isinstance(obj, dict):
        return {k:canonical(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [canonical(v) for v in obj]
    return float(format(obj, ".12g")) if isinstance(obj, float) else obj


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    result = json.dumps(canonical(compute()), ensure_ascii=False, indent=2) + "\n"
    target = HERE / "results.json"
    if args.check:
        if target.read_text(encoding="utf-8") != result:
            raise SystemExit("2597 primary result mismatch")
    else:
        target.write_text(result, encoding="utf-8")
    print("2597 primary OK", hashlib.sha256(result.encode("utf-8")).hexdigest()[:12])
