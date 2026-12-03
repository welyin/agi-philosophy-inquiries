"""Exact number-resolved passive-divider check for the independent audit."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path


def disk_polynomial(n, m):
    """Coefficients in the variables a and conjugate(a)."""
    result = defaultdict(int)
    for k in range(min(n, m) + 1):
        scale = math.comb(n, k) * math.comb(m, k)
        for j in range(k + 1):
            result[n - k + j, m - k + j] += (
                scale * math.comb(k, j) * (-1) ** (k - j)
            )
    return result


def disk_overlap(left, right):
    value = F(0)
    for (a, b), x in left.items():
        for (c, d), y in right.items():
            if b + c == a + d:
                value += F(x * y, b + c + 1)
    return value


def distribution(n, m, transmission):
    """Expand the two transformed creation operators in the number basis."""
    if transmission == 1:
        return {n - m: F(1)}
    if transmission == 0:
        return {0: F(1)}
    reflectance = 1 - transmission
    result = {}
    for final_b in range(n + m + 1):
        reduced = sum(
            (-1) ** i * math.comb(n, i) * math.comb(m, final_b - i)
            * (transmission / reflectance) ** i
            for i in range(max(0, final_b - m), min(n, final_b) + 1)
        )
        normalization = F(math.factorial(n + m - final_b) * math.factorial(final_b),
                          math.factorial(n) * math.factorial(m))
        result[final_b - m] = (
            normalization * reflectance ** (n + final_b)
            * transmission ** (m - final_b) * reduced ** 2
        )
    assert sum(result.values()) == 1
    return result


def calculate():
    labels = [(n, total - n) for total in range(7) for n in range(total + 1)]
    all_polynomials = {label: disk_polynomial(*label) for label in labels}
    for nm, left in all_polynomials.items():
        for rs, right in all_polynomials.items():
            weight = F(1, 1 + sum(nm)) if nm == rs else F(0)
            assert disk_overlap(left, right) == weight
    for n, m in labels:
        for t in (F(1, 4), F(1, 2), F(3, 4)):
            # z=(3+4i)/5 tests both orientation and off-real-axis powers.
            z = (3 + 4j) / 5
            a = 1 - float(t) + float(t) * z
            via_disk = sum(coef * a ** x * a.conjugate() ** y
                           for (x, y), coef in all_polynomials[n, m].items())
            via_number = sum(float(prob) * z ** q
                             for q, prob in distribution(n, m, t).items())
            assert abs(via_disk - via_number) < 3e-13

    r, s, eps = F(1, 3), F(1, 2), F(1, 72)
    delta = {(2, 2): 1, (2, 1): -1, (1, 2): -1,
             (1, 0): 1, (0, 1): 1, (0, 0): -1}
    for j in range(3):
        assert sum(d for (n, m), d in delta.items() if n == j) == 0
        assert sum(d for (n, m), d in delta.items() if m == j) == 0
    assert sum(n * m * d for (n, m), d in delta.items()) == 0
    mutual_information = 0.0
    for (n, m), d in delta.items():
        old = (1 - r) * (1 - s) * r ** n * s ** m
        new = old + eps * d
        assert new > 0
        mutual_information += float(new) * math.log(float(new / old))
    summaries = {}
    for t in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
        diffs = defaultdict(F)
        for (n, m), d in delta.items():
            for q, prob in distribution(n, m, t).items():
                diffs[q] += eps * d * prob
        assert all(sum(q ** k * v for q, v in diffs.items()) == 0 for k in (0, 1, 2))
        if t == 1:
            assert all(v == 0 for v in diffs.values())
        parity = sum((1 if q % 2 == 0 else -1) * v for q, v in diffs.items())
        a = 1 - 2 * t
        independent_parity = (1 - r) * (1 - s) / (1 - (r + s) * a + r * s)
        summaries[str(t)] = {
            "delta_net_heat_probability": {str(q): str(v) for q, v in sorted(diffs.items()) if v},
            "expectation_minus_one_to_q": [str(independent_parity), str(independent_parity + parity)],
            "even_probabilities": [str((1 + independent_parity) / 2),
                                   str((1 + independent_parity + parity) / 2)],
        }
    even = list(map(F, summaries["3/4"]["even_probabilities"]))
    gap = abs(even[0] - even[1])
    assert gap == F(3, 128)
    return {
        "assumptions": "Two lossless, equally spaced boson modes; same source across settings; ideal local TPM.",
        "number_sector_cutoff_for_exact_gram_test_only": 6,
        "number_of_exact_schur_inner_products": len(labels) ** 2,
        "r_s_epsilon": [str(r), str(s), str(eps)],
        "positive_correlated_input_mutual_information_nats": round(mutual_information, 12),
        "transmission_settings": summaries,
        "one_setting_even_probability_gap": str(gap),
        "known_hypotheses_sufficient_iid_trials_95pct": math.ceil(2 * math.log(40) / float(gap) ** 2),
        "independent_comparison_sufficient_iid_trials_per_batch_joint95pct":
            math.ceil(8 * math.log(80) / float(gap) ** 2),
        "tail_bound_above_total_24": round(float(r ** 13 + s ** 13), 12),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    result = calculate()
    encoded = (json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode()
    if args.check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit("Independent result mismatch")
    else:
        path.write_bytes(encoded)
    print("PASS", hashlib.sha256(encoded).hexdigest()[:12])


if __name__ == "__main__":
    main()
