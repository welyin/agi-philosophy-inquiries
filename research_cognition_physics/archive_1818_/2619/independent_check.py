"""Audit of conditional calorimetry with two recoil amplitudes. hbar=w=1."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


def laguerre(n, d, x):
    """Generalized Laguerre polynomial, ascending through powers in its sum."""
    return math.fsum(math.comb(n + d, n - j) * (-x) ** j / math.factorial(j)
                     for j in range(n + 1))


def displacement_element(n, k, eta):
    low, high = sorted((n, k))
    difference = high - low
    return (math.exp(-eta ** 2 / 2) * (1j * eta) ** difference
            * math.sqrt(math.factorial(low) / math.factorial(high))
            * laguerre(low, difference, eta ** 2))


def kernel_rows(n_in=39, n_out=60):
    # q^2*sigma0^2=1/4; eta includes the mass-fraction lever arm.
    q_sigma = 0.5
    phase = 2 * math.pi
    result = []
    for n in range(n_in):
        for k in range(n_out):
            left = cmath.exp(-1j * 2 * phase / 3) * displacement_element(n, k, -2 * q_sigma / 3)
            right = 2 * cmath.exp(1j * phase / 3) * displacement_element(n, k, q_sigma / 3)
            result.append((n, k, abs(left + right) ** 2 / 2, abs(left - right) ** 2 / 2))
    return result


def measure(rows, beta, accepted_changes=None):
    r = math.exp(-beta)
    incoming = r / (1 - r)
    out = []
    for s in (2, 3):
        receipts = [(row[0], row[1], (1 - r) * r ** row[0] * row[s])
                    for row in rows if accepted_changes is None or row[1] - row[0] in accepted_changes]
        rate = math.fsum(p for n, k, p in receipts)
        old = math.fsum(n * p for n, k, p in receipts) / rate
        new = math.fsum(k * p for n, k, p in receipts) / rate
        out.append(dict(rate=rate, prior_bias=old - incoming,
                        spectrum_transfer=new - old, calorimeter_receipt=new - incoming))
    for s in out:
        s["acceptance_proportion_among_flags"] = s["rate"] / sum(t["rate"] for t in out)
    return out


def analytic(beta, sign):
    thermal = 1 / math.expm1(beta)
    C = math.exp(-0.125 * (1 + 2 * thermal))
    dC = 0.25 * thermal * (1 + thermal) * C
    S = 5 + 4 * sign * C
    total_transfer = 0.5 / S
    internal_transfer = total_transfer - 1 / 18
    shift = -4 * sign * dC / S
    return dict(rate=S / 2, prior_bias=shift, spectrum_transfer=internal_transfer,
                calorimeter_receipt=internal_transfer + shift,
                acceptance_proportion_among_flags=S / 10)


def odds_audit(rows, beta, changes):
    center = measure(rows, beta, changes)
    step = 2e-5
    low = measure(rows, beta - step, changes)
    high = measure(rows, beta + step, changes)
    log_odds = lambda pair: math.log(pair[0]["rate"] / pair[1]["rate"])
    minus_slope = -(log_odds(high) - log_odds(low)) / (2 * step)
    observed = center[0]["prior_bias"] - center[1]["prior_bias"]
    assert abs(observed - minus_slope) < 2e-9
    def branch_log_probability(pair):
        return math.log(pair[0]["acceptance_proportion_among_flags"])
    naive = -(branch_log_probability(high) - branch_log_probability(low)) / (2 * step)
    return {"flag_data": center, "minus_log_odds_slope": minus_slope,
            "calorimeter_minus_spectral_difference_of_flags": observed,
            "plus_flag_bias_from_normalized_fraction_only": naive,
            "single_flag_fraction_method_error": naive - center[0]["prior_bias"]}


def round_numbers(obj):
    if isinstance(obj, dict):
        return {k: round_numbers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_numbers(v) for v in obj]
    if isinstance(obj, float):
        return round(obj, 9) + 0.
    return obj


def calculate():
    beta = math.log(3)
    rows = kernel_rows()
    full = odds_audit(rows, beta, None)
    for i, sign in enumerate((1, -1)):
        exact = analytic(beta, sign)
        assert max(abs(exact[k] - full["flag_data"][i][k]) for k in exact) < 6e-13
    # No which-center tag: only resolve two energy lines of the original + amplitude.
    same_amplitude = [(n, k, 2 * plus if k == n else 0.,
                       2 * plus if k == n + 1 else 0.) for n, k, plus, minus in rows]
    two_lines = odds_audit(same_amplitude, beta, None)
    assert abs(two_lines["flag_data"][0]["spectrum_transfer"]) < 1e-14
    assert abs(two_lines["flag_data"][1]["spectrum_transfer"] - 1) < 1e-14
    partial = odds_audit(rows, beta, {0, 1})
    assert abs(partial["single_flag_fraction_method_error"]) > .005
    assert full["flag_data"][0]["spectrum_transfer"] > 0 > full["flag_data"][0]["calorimeter_receipt"]
    inclusive_weighted = sum(f["acceptance_proportion_among_flags"] * f["calorimeter_receipt"]
                             for f in full["flag_data"])
    assert abs(inclusive_weighted - (0.1 - 1 / 18)) < 2e-14
    return round_numbers({
        "hypothesis": "Harmonic relative mode and degenerate center labels, complete SWAP; model prediction.",
        "parameters": {"m1": 1, "m2": 2, "c1": 1, "c2": 2, "q_squared": 1 / 3,
                       "q_times_rest_distance_over_pi": 2, "q_squared_times_ground_variance": .25,
                       "beta_times_hbar_omega": beta, "CM_energy_per_event": 1 / 18},
        "rate_normalization": "Common weak-event prefactor suppressed. Numbers in two-instrument rows are intensities.",
        "original_untagged_elastic_vs_one_excitation": two_lines,
        "full_intensities_and_odds": full,
        "only_elastic_and_one_excitation_energy_window": partial,
        "weighted_inclusive_oscillator_energy": inclusive_weighted,
        "fock_cutoffs_for_independent_numerical_comparison": [38, 59],
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opt = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    result = calculate()
    data = (json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode()
    if opt.check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit("independent result mismatch")
    else:
        path.write_bytes(data)
    print("PASS", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
