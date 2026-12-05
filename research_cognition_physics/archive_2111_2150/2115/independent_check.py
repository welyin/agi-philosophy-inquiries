"""Echo of a COM-excited pair after a sudden switch to a free 1D trap."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
CUTOFF = 32768


def shift(source_g):
    target = source_g / math.sqrt(2)
    lo, hi = 0.0, 1.0
    for _ in range(64):
        v = (lo + hi) / 2
        value = v * math.gamma((1 - v) / 2) / math.gamma(1 - v / 2)
        if value < target:
            lo = v
        else:
            hi = v
    return (lo + hi) / 2


def interval(lo, hi, decimal_places=7):
    scale = 10 ** decimal_places
    return [math.floor((lo - 1e-12) * scale) / scale,
            math.ceil((hi + 1e-12) * scale) / scale]


def evaluate(source_g):
    v = shift(source_g)
    gamma = source_g / math.sqrt(2 * math.pi)
    weights, alternating_weights, alternating_contact = [], [], []
    coeff = 1.0
    for n in range(CUTOFF + 1):
        den = 2 * n - v
        w = coeff / den**2
        sign = (-1) ** n
        weights.append(w)
        alternating_weights.append(sign * w)
        alternating_contact.append(sign * coeff / den)
        coeff *= (2 * n + 1) / (2 * n + 2)
    norm = math.fsum(weights)
    alt = math.fsum(alternating_weights)
    contact = math.fsum(alternating_contact)
    tail = 2 / (3 * math.sqrt(math.pi) * (2 - v / CUTOFF) ** 2 * CUTOFF**1.5)
    first_omitted = coeff / (2 * (CUTOFF + 1) - v)
    # These hold for the registered ground branches. Positivity permits squaring.
    assert alt > tail and contact < -first_omitted
    a_lo = (alt - tail) / (norm + tail)
    a_hi = (alt + tail) / norm
    p_lo, p_hi = a_lo**2, a_hi**2
    assert 0 < a_lo < a_hi < 1
    work_lo = gamma * ((abs(contact) - first_omitted)**2 - 1 / gamma**2) / (norm + tail)
    work_hi = gamma * ((abs(contact) + first_omitted)**2 - 1 / gamma**2) / norm
    assert work_lo > (2 - v) * (1 - p_hi) > 0
    # An independent spectral identity from the expectation of bare energy.
    kinetic_n = math.fsum(2 * n * w for n, w in enumerate(weights))
    mean_upper = v - 1 / (gamma * (norm + tail))
    mean_lower = v - 1 / (gamma * norm)
    assert kinetic_n / (norm + tail) <= mean_upper
    assert mean_lower <= (kinetic_n + 4 / (math.sqrt(math.pi)
        * (2 - v / CUTOFF)**2 * math.sqrt(CUTOFF))) / norm
    half_width = 0.02
    score = lambda a: (1 + a)**2 / (2 * (1 + a**2))
    ceilings = {}
    for threshold in (0.99, 0.999, 0.9999):
        running = 0.0
        for n, weight in enumerate(weights):
            previous = running
            running += weight
            if running / (norm + tail) >= threshold:
                assert previous / norm < threshold
                ceilings[str(threshold)] = {"highest_bare_n": 2*n,
                    "minimum_off_switch_work_ceiling_in_hbar_omega": round(2*n - v, 7)}
                break
    return {
        "dimensionless_shift": round(v, 10),
        "bare_carrier_probability": interval(1 / (v*v*(norm + tail)), 1 / (v*v*norm)),
        "first_even_sideband_to_carrier": round(0.5 * (v / (2 - v))**2, 10),
        "bare_level_coverage_for_sudden_change": ceilings,
        "quarter_period_amplitude": interval(a_lo, a_hi),
        "quarter_period_return_probability": interval(p_lo, p_hi),
        "half_period_return_probability": 1,
        "complete_switch_cycle_work_in_hbar_omega": interval(work_lo, work_hi),
        "work_lower_from_return_and_interlacing": interval(
            (2 - v) * (1 - p_hi), (2 - v) * (1 - p_lo))[0],
        "bare_excitation_mean_in_hbar_omega": interval(mean_lower, mean_upper),
        "timing_window_return_probability": interval(
            max(0.0, a_lo - half_width * mean_upper)**2,
            min(1.0, a_hi + half_width * mean_upper)**2),
        "Bell_code_acceptance": interval((1 + p_lo) / 2, (1 + p_hi) / 2),
        "Bell_target_probability_per_preparation": interval((1 + a_lo)**2/4, (1 + a_hi)**2/4),
        "Bell_conditional_fidelity": interval(score(a_lo), score(a_hi))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = {"max_bare_even_level": 2 * CUTOFF, "half_width_in_omega_t": 0.02,
               "two_atom_model_at_printed_couplings": {
                   str(g): evaluate(g) for g in (0.36, 1.14, 2.80)}}
    payload = json.dumps(results, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    target = HERE / "independent_results.json"
    if args.check:
        if payload != target.read_text(encoding="utf-8"):
            raise SystemExit("independent result mismatch")
    else:
        target.write_text(payload, encoding="utf-8")
    print(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12])


if __name__ == "__main__":
    main()
