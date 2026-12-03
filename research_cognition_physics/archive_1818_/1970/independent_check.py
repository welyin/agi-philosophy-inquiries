"""Independent finite angular reservoir check for R1970; no third-party packages."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path


def history(n, sign, separate=False):
    """The first n-1 charges have known sign +. The last charge is retained."""
    output = {}
    for word in itertools.product((1, -1), repeat=n):
        reservoir = tuple(-h for h in word) if separate else -sum(word)
        coefficient = sign if word[-1] == -1 else 1
        output[word] = (reservoir, coefficient)
    return output


def discrimination(n, separate):
    """Exact Helstrom trace distance as a sum over orthogonal reservoirs."""
    pos = history(n, 1, separate)
    neg = history(n, -1, separate)
    blocks = {}
    for word, (reservoir, alpha) in pos.items():
        assert neg[word][0] == reservoir
        count, inner = blocks.get(reservoir, (0, 0))
        blocks[reservoir] = count + 1, inner + alpha * neg[word][1]
    distance = sum(math.sqrt(count * count - inner * inner)
                   for count, inner in blocks.values()) / (2 ** n)
    return (1 + distance) / 2


def energy_ledger(n, energy=10):
    rows = []
    for j in range(n + 1):
        matter_energy, momentum = energy - j, -j
        mass2 = matter_energy ** 2 - momentum ** 2
        assert mass2 == energy ** 2 - 2 * energy * j and mass2 > 0
        rows.append({"photons_delivered": j, "matter_energy": matter_energy,
                     "matter_axial_momentum": momentum, "matter_mass_squared": mass2})
    return rows


def calculate():
    for sign in (1, -1):
        run = history(2, sign)
        assert run[(-1, 1)] == (0, 1)
        assert run[(1, -1)] == (0, sign)
        assert run[(1, 1)] == (-2, 1) and run[(-1, -1)] == (2, sign)
    assert history(2, 1, True)[(-1, 1)][0] != history(2, 1, True)[(1, -1)][0]
    identification = {}
    for n in (1, 2, 3, 4, 8):
        same = discrimination(n, False)
        separate = discrimination(n, True)
        predicted = .5 + sum(math.comb(n, k) * math.sqrt(k * (n-k))
                             for k in range(n+1)) / (n * 2 ** n)
        assert math.isclose(same, predicted, abs_tol=1e-12) and separate == .5
        identification[str(n)] = {"shared": round(same, 10), "separate": separate}
    r = 4
    success = 1 - Fraction(1, 2) ** r
    spent = sum(2 * Fraction(1, 2) ** j for j in range(r))
    good, overlap = Fraction(98, 100), Fraction(9, 10)
    return {"energy_example_in_photon_units": energy_ledger(2),
            "received_all_photons_equal_priors_helstrom": identification,
            "coherent_two_slot_success_per_delivered_pair": .5,
            "unlimited_mean_photons_if_retry_permitted": 4,
            "capped_at_four_batches": {"success_probability": float(success),
                                        "mean_photons_per_initial_trial": float(spent)},
            "example_good_herald_fraction": float(good),
            "example_verified_real_path_overlap_lower_bound": float(overlap),
            "worst_case_correct_given_herald": float(good * (1 + overlap) / 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    body = json.dumps(result, indent=2, sort_keys=True) + "\n"
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise SystemExit("Stored independent results differ")
    else:
        path.write_text(body, encoding="utf-8")
    print("1970 independent", hashlib.sha256(body.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
