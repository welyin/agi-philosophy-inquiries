"""Belle angular identifiability and the two z moments in the pion-pair GDA."""

import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path


def bin_moment(index, power):
    left, right = F(index, 5), F(index + 1, 5)
    return (right ** (power + 1) - left ** (power + 1)) / ((right - left) * (power + 1))


def angular_coefficients(hold):
    seed = (0, 2, 4)
    rows = [[bin_moment(i, p) for i in seed] + [bin_moment(hold, p)] for p in (0, 2, 4)]
    for index in range(3):
        pivot = rows[index][index]
        rows[index] = [v / pivot for v in rows[index]]
        for other in range(3):
            if other != index:
                factor = rows[other][index]
                rows[other] = [a - factor * b for a, b in zip(rows[other], rows[index])]
    return [row[-1] for row in rows]


def results():
    seed = (0, 2, 4)
    checks = {}
    for hold in (1, 3):
        weights = angular_coefficients(hold)
        for power in (0, 2, 4):
            assert sum(a * bin_moment(i, power) for a, i in zip(weights, seed)) == bin_moment(hold, power)
        checks[str(hold + 1)] = [str(w) for w in weights]
    mass_shift = (F(1, 5) - F(3, 5) / 3 - F(1, 7) + F(3, 5) / 5) / 4
    hard_shift = F(1, 5) - F(3, 5) / 3
    assert hard_shift == 0 and mass_shift == -F(1, 175)

    # Table III of Kumano, Song & Teryaev, alpha at their declared fit scale.
    conversions = {}
    for name, alpha, sigma in [("set1", F(801, 1000), F(42, 1000)),
                                ("set2", F(1157, 1000), F(132, 1000))]:
        ratio = lambda a: a / (2 * (2 * a + 3))
        conversions[name] = [round(float(ratio(x)), 9) for x in (alpha - sigma, alpha, alpha + sigma)]
    # Fit outputs of Belle, Table XI. Fractions of squared form factors only.
    tff = {}
    for q2, triple in [("8.92", [24, 16, 28]), ("24.25", [16, 6, 6])]:
        total = sum(n*n for n in triple)
        tff[q2] = {"helicity_tff_x1000": triple,
                   "central_normalized_squares": [round(n*n / total, 9) for n in triple]}

    # Unit normalized angular densities on [0,1] in a pure helicity channel.
    # The 2(1-P2)/3 amplitude equals (1-x^2) at every x.
    q = [F(15, 8), -F(15, 4), F(15, 8)]
    normalized_bins = [sum(a * bin_moment(i, p) / 5 for a, p in zip(q, (0, 2, 4))) for i in range(5)]
    assert sum(normalized_bins) == 1
    for hold in (1, 3):
        assert sum(w * normalized_bins[i] for w, i in zip(angular_coefficients(hold), seed)) == normalized_bins[hold]
    return {"five_bin_holdouts_from_bins_1_3_5": checks,
            "indistinguishable_helicity_bin_probabilities": [str(x) for x in normalized_bins],
            "fixed_scale_null_hard_and_emt_integrals": [str(hard_shift), str(mass_shift)],
            "single_parameter_moment_ratios_low_center_high": conversions,
            "belle_table_XI_resonance_fit": tff}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    saved = Path(__file__).with_name("independent_results.json")
    payload = (json.dumps(results(), indent=2, allow_nan=False) + "\n").encode()
    if args.check:
        if saved.read_bytes() != payload:
            raise SystemExit("independent_results.json differs")
    else:
        with saved.open("xb") as stream:
            stream.write(payload)
    print("2404 independent", hashlib.sha256(payload).hexdigest()[:12])
