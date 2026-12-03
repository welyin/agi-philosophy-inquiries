"""Cross talk in a calibrated optical TES, from unobserved source locations."""
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path
import sys


RESULTS = Path(__file__).with_name("independent_results.json")


def decimal(x):
    return float(f"{float(x):.11g}")


def poisson_tail(mean, minimum):
    term = math.exp(-mean) * mean**minimum / math.factorial(minimum)
    terms = [term]
    for k in range(minimum + 1, minimum + 60):
        term *= mean / k
        terms.append(term)
    return math.fsum(terms)


def run():
    quantum = F("3.06")
    eta_old, eta_new = F(".024"), F(".20")
    coefficient = lambda eta: eta / (1 - eta)
    # Three unobserved source areas with distinct weights.  All energy
    # paths equal saturates Cauchy-Schwarz, a redistributed response exceeds it.
    mu, slope = F(10), F(".02")
    off_rates = [F(".20") / eta_new, F(".10") / eta_new, F(".50") / eta_new]
    r_total = sum(off_rates)
    floor = quantum**2 * mu*slope**2*coefficient(eta_new)
    variance = lambda gains: quantum**2*mu*sum(r*a*a for r, a in zip(off_rates, gains))
    equal = [slope / r_total] * 3
    localized = [slope / off_rates[0], F(0), F(0)]
    for model in (equal, localized):
        assert sum(a*r for a, r in zip(model, off_rates)) == slope
    assert variance(equal) == floor < variance(localized)

    # A separate proposed all-start weak-fluence filter. Every listed
    # bound, other than the apparatus values cited in the text, is a design input.
    low, high = F("1.20"), F("2.20")
    noise_margin, max_gain = F(".60"), F(".05")
    minimum = math.ceil((low-noise_margin)/(quantum*max_gain))
    assert high < quantum-noise_margin and minimum == 4
    assert (minimum-1)*quantum*max_gain+noise_margin < low
    false_noise = 1e-7
    trials = []
    for nbar in (.005, .01):
        mean = nbar*float(r_total)
        false_multi = poisson_tail(mean, minimum)
        upper = false_multi + false_noise
        trials.append({"target_mean": nbar, "unmonitored_mean_cap": decimal(mean),
                       "poisson_tail": decimal(false_multi),
                       "all_start_weak_only_upper": decimal(upper),
                       "hypothetical_observed_1ppm_excess_floor": decimal(max(0, 1e-6-upper))})
    return {
        "author_primary": "10.1109/TASC.2021.3053506",
        "apparatus_report_approx": {"primary_eV": decimal(quantum), "infill_eV": 1.66,
             "satellite_amplitude_coefficient": .00045, "infill_width_eV_FWHM": .5,
             "TES3_optical_couplings_two_cooldowns": [decimal(eta_old), decimal(eta_new)]},
        "sharp_variance_floor_coefficients": {
            "before": decimal(coefficient(eta_old)), "after": decimal(coefficient(eta_new)),
            "coefficient_ratio_only_at_fixed_slope_and_flux": decimal(coefficient(eta_new)/coefficient(eta_old))},
        "two_models_equal_slope": {"target_mean": decimal(mu), "measured_slope_example": decimal(slope),
             "variance_spread_eV2": decimal(variance(equal)), "variance_single_source_eV2": decimal(variance(localized)),
             "identical_centroid_shift_eV": decimal(quantum*mu*slope)},
        "proposed_not_observed": {"satellite_window_eV": [decimal(low), decimal(high)],
             "weak_gain_cap": decimal(max_gain), "maximum_noise_except_rare_tails_eV": decimal(noise_margin),
             "rare_tail_probability_bound": false_noise, "minimum_other_hits": minimum, "examples": trials},
        "single_parent_conditional": {"satellite_to_parent_energy_ratio": decimal(F("1.66")/quantum),
             "parent_minus_satellite_eV": decimal(quantum-F("1.66"))},
    }


if __name__ == "__main__":
    data = (json.dumps(run(), indent=2) + "\n").encode()
    if sys.argv[1:] == ["--check"]:
        assert RESULTS.read_bytes() == data
    elif sys.argv[1:]:
        raise SystemExit("Usage: independent_check.py [--check]")
    else:
        with RESULTS.open("xb") as out:
            out.write(data)
    print(hashlib.sha256(data).hexdigest()[:12])
