"""Independent-beam closure and a charge-filtered kaon two-decay time test."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def ratio(delta):
    return (1 + delta) / (1 - delta)


def integral(exponent, start, stop):
    return (cmath.exp(-exponent * start) - cmath.exp(-exponent * stop)) / exponent


def kernels(width_ratio, frequency, interval):
    lower, upper = interval
    h = integral(1, lower, upper).real + integral(width_ratio, lower, upper).real
    c = 2 * integral((1 + width_ratio) / 2 - 1j * frequency, lower, upper).real
    return h, c


def rate(pair, overlap):
    h, cosine = pair
    return h - cosine * overlap


def solve_overlap(first, second, count_ratio):
    return (first[0] - count_ratio * second[0]) / (first[1] - count_ratio * second[1])


def fmt(number):
    return float(f"{number:.12g}")


def calculate():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    dl, stat_l, sys_l = cfg["ktev_L_electron_asymmetry"]
    ds, stat_s, sys_s = cfg["kloe_2001_2002_S_electron_asymmetry"]
    kloe = cfg["kloe_2023"]
    clock = cfg["proper_clock"]
    ell = clock["tauS_s"] / clock["tauL_s"]
    omega = clock["tauS_s"] * clock["delta_m_over_hbar_per_s"]
    rl, early_minus_over_plus = ratio(dl), ratio(-ds)
    err_l = 2 * math.hypot(stat_l, sys_l) / (1 - dl)**2
    err_s = 2 * math.hypot(stat_s, sys_s) / (1 + ds)**2
    r4, stat4, sys4 = kloe["R4_CP"]
    leak = cfg["example_leak_bound"]
    amp = (leak["abs_eta_pipi_max"] * leak["sqrt_S_over_L_electron_width_max"]
           * math.exp(-.5 * (1 - ell) * kloe["late_range_tauS"][0]))
    # Stable evaluation of ((1+a)/(1-a))^2 - 1.
    late_ratio_fractional_bound = 4 * amp / (1 - amp)**2
    pairs = [kernels(ell, omega, interval) for interval in cfg["same_charge_windows_tauS"]]
    determinant = pairs[0][0] * pairs[1][1] - pairs[1][0] * pairs[0][1]
    assert abs(determinant) > 1
    observations = []
    for overlap in cfg["test_products"]:
        rates = [rate(pair, overlap) for pair in pairs]
        observed = rates[0] / rates[1]
        recovered = solve_overlap(pairs[0], pairs[1], observed)
        assert abs(recovered - overlap) < 1e-12
        assert abs(rate(pairs[2], recovered) / rate(pairs[1], recovered) - rates[2] / rates[1]) < 1e-12
        observations.append({"w": overlap, "early_over_middle": fmt(observed),
                             "third_over_middle": fmt(rates[2] / rates[1])})
    # independent Hilbert-space calculation, normalized energy histories times
    # equal charge decay amplitudes with an unobserved 2-state form factor.
    h, cosine = pairs[0]
    for source, nu in [(1, .98), (.98, 1), (1, .96)]:
        uniform = [1., 0.]
        long_shape = [math.sqrt(nu), math.sqrt(1 - nu)]
        inner_product = sum((a * b) * (bp * ap) for a, b in zip(uniform, long_shape)
                            for ap, bp in zip(uniform, long_shape))
        assert abs(h - source * cosine * inner_product - rate(pairs[0], source * nu)) < 1e-12
    # Compensating internal decay phases keep the COMPLETE absorptive matrix,
    # including its off diagonal, while changing the same-charge joint rates.
    weight_ratio = math.sqrt(rl * ratio(ds))
    plus = math.sqrt(.98)
    minus = -1 + (1 - plus) * weight_ratio
    assert -1 <= minus <= 1
    assert abs(weight_ratio * plus + minus - (weight_ratio - 1)) < 1e-14
    for target in (plus, minus):
        angle = math.acos(target)
        local = [cmath.exp(1j * sign * angle) / math.sqrt(2) for sign in [-1, 1]]
        assert all(abs(abs(value)**2 - .5) < 1e-14 for value in local)
        assert abs(sum(local) / math.sqrt(2) - target) < 1e-14
    return {
        "independent_late_beam_R4": fmt(rl),
        "independent_late_beam_R4_linearized_error": fmt(err_l),
        "R4_combined_pull_distinct_experiments_quadrature": fmt((r4 - rl) / math.sqrt(stat4**2 + sys4**2 + err_l**2)),
        "short_crash_tag_R2": fmt(early_minus_over_plus),
        "short_crash_tag_R2_linearized_error": fmt(err_s),
        "R2_measured_minus_transferred": fmt(kloe["R2_CP"][0] - early_minus_over_plus),
        "asymptotic_double_semileptonic_pp_over_mm": fmt(rl * ratio(ds)),
        "conditional_late_interference_ratio_relative_error_max": fmt(late_ratio_fractional_bound),
        "same_charge_kernels_H_C": [[fmt(a), fmt(b)] for a, b in pairs],
        "two_bin_determinant": fmt(determinant),
        "heldout_shape": observations,
        "fixed_absorptive_matrix_competitor": {
            "plus_normalized_amplitude_overlap": fmt(plus),
            "minus_normalized_amplitude_overlap": fmt(minus),
            "minus_squared_overlap": fmt(minus**2),
            "minimum_wrong_to_right_weighted_amplitude_for_nu_098":
                fmt(math.sqrt((1 - plus) / (1 + plus))),
            "second_charge_early_over_middle": fmt(rate(pairs[0], minus**2) / rate(pairs[1], minus**2))
        },
        "equal_halfwidth_req_first_ratio_for_w_1_vs_098":
            fmt(abs(observations[1]["early_over_middle"] - observations[0]["early_over_middle"]) / 2),
        "w_096_allowed_nu_if_fourpion_common_c_gt_097": [.96,fmt(.96 / .97)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = calculate()
    output = json.dumps(data, indent=2, allow_nan=False) + "\n"
    path = HERE / "results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf8")) != data:
            raise SystemExit("stored results differ")
    else:
        path.write_text(output, encoding="utf8")
    print("1936 main", hashlib.sha256(output.encode()).hexdigest()[:12])
