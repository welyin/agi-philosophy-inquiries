"""Finite-outcome cross-checks for the four radiation-mode hypotheses."""

from fractions import Fraction
from itertools import combinations, product
import hashlib
import json
import math
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
BIN_MASSES = (Fraction(1, 2), Fraction(1, 4), Fraction(1, 8), Fraction(1, 8))
BINS = tuple(range(4))  # 0, 1, 2, and >=3 with its exact probability


def law(eta):
    table = {}
    for counts in product(BINS, repeat=4):
        sign = (-1) ** sum(n > 0 for n in counts)
        table[counts] = math.prod(BIN_MASSES[n] for n in counts) * (1 + eta * sign)
    assert sum(table.values()) == 1 and min(table.values()) >= 0
    return table


def marginal(table, keep):
    result = {}
    for counts, weight in table.items():
        key = tuple(counts[j] for j in keep)
        result[key] = result.get(key, 0) + weight
    return result


def entropy(table):
    return -sum(float(p) * math.log(float(p)) for p in table.values() if p)


def detector(efficiency, dark):
    u = 2 * (1-dark)/(1+efficiency) - 1
    v = 2 * (1-dark)*efficiency/(1+efficiency)
    # Independent discrete summation, omitted probability below 2^-79.
    response = [2*(1-dark)*(1-efficiency)**n-1 for n in range(80)]
    average = sum(y / 2**(n+1) for n, y in enumerate(response))
    contrast = sum(y*(1 if n == 0 else -1) / 2**(n+1) for n, y in enumerate(response))
    assert abs(average-u) < 1e-13 and abs(contrast-v) < 1e-13
    return u, v


def calculate():
    null = law(0)
    correlated = law(1)
    marginal_count = 0
    for size in (1, 2, 3):
        for keep in combinations(range(4), size):
            assert marginal(null, keep) == marginal(correlated, keep)
            marginal_count += 1
    loss = entropy(null) - entropy(correlated)
    assert abs(loss - math.log(2)) < 1e-12
    high = (1, 1, 0, 0)
    low = (0, 0, 1, 0)
    deposits = {}
    for label, eta in (("uncorrelated", 0), ("intermediate", Fraction(1,3)), ("four_way", 1)):
        table = law(eta)
        drift = table[high] - table[low]
        assert drift == Fraction(3*eta-1, 64)
        deposits[label] = {"deposit": str(table[high]), "withdraw": str(table[low]),
                           "net_mean_in_killing_gap": str(drift)}
    u, v = detector(0.8, 0.01)
    # Calibration is independent for each of the four on/off ports.
    u_min = detector(0.82, 0.012)[0]
    u_max = detector(0.78, 0.008)[0]
    v_min = detector(0.78, 0.012)[1]
    null_upper = u_max**4
    alternative_lower = u_min**4 + v_min**4
    gap = alternative_lower-null_upper
    trials = math.ceil(8*math.log(20)/gap**2)
    def f(x):
        return round(x, 10)
    return {
        "identical_proper_marginals_checked": marginal_count,
        "entropy_in_kB": {"product": f(8*math.log(2)), "correlated": f(7*math.log(2)),
                          "difference": f(loss)},
        "three_level_work_receiver": deposits,
        "nominal_four_sign_mean": {"uncorrelated": f(u**4), "four_way": f(u**4+v**4)},
        "global_parity_test": {"null_upper": f(null_upper), "alternative_lower": f(alternative_lower),
                               "threshold": f((alternative_lower+null_upper)/2),
                               "independent_complete_trials": trials,
                               "hoeffding_each_error_upper": f(math.exp(-trials*gap**2/8))},
        "finite_count_bin": {"largest_resolved_number": 15, "any_overflow_probability_upper": 4/2**16}}


output = HERE / "independent_results.json"
data = (json.dumps(calculate(), ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
if "--check" in sys.argv:
    if data != output.read_bytes():
        raise SystemExit("stored results differ")
else:
    output.write_bytes(data)
print(hashlib.sha256(data).hexdigest()[:12])
