"""Exact rational influence bounds for bounded gauge-link observables."""
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))


def return_counts(maximum):
    counts = [1] + [0] * (maximum // 2)
    for _ in range(4):
        counts = [sum(math.comb(2*m, 2*j) * math.comb(2*j, j) * counts[m-j]
                      for j in range(m+1)) for m in range(len(counts))]
    return counts


def evaluate():
    counts = return_counts(max(k["cutoff"] for k in CFG["cases"]))
    assert counts[:4] == [1, 8, 168, 5120]
    results = []
    for case in CFG["cases"]:
        flavors = case["flavors"]
        kappa, t = map(Fraction, [case["kappa"], case["weight"]])
        cutoff = case["cutoff"]
        y = 8 * kappa * t
        assert y < 1 and cutoff % 2 == 0
        def probability(n):
            return Fraction(counts[n//2], 8**n)
        factor = Fraction(flavors, 4)
        finite = factor * sum((n-1) * y**n * probability(n)
                              for n in range(4, cutoff+1, 2))
        first = cutoff + 2
        tail = (factor * probability(cutoff) * y**first *
                ((first - 1)/(1 - y*y) + 2*y*y/(1-y*y)**2))
        contracted = finite + tail
        assert contracted < 1
        # Distance factors are rational since exp(-alpha*r) = t^(-2r).
        at_distance = {str(r): min(1.0, float(4 / ((1-contracted)*t**(2*r))))
                       for r in CFG["separations"]}
        results.append({"flavors": flavors, "kappa": float(kappa), "cutoff": cutoff,
                        "open_or_even_periods_above_cutoff": True, "weight": float(t),
                        "short_walk_contribution_upper": float(finite),
                        "all_long_walks_upper": float(tail), "influence_upper": float(contracted),
                        "inverse_decay_length_lower": 2 * math.log(float(t)),
                        "correlation_length_upper": 1 / (2 * math.log(float(t))),
                        "connected_sine_bounds": at_distance})
    return {"cases": results}


def match(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(match(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(match(a, b) for a, b in zip(x, y))
    return math.isclose(x, y, rel_tol=3e-13, abs_tol=1e-300)


if __name__ == "__main__":
    result = evaluate()
    target = HERE / "results.json"
    if "--check" in sys.argv:
        assert match(result, json.loads(target.read_text(encoding="utf8")))
        print("All correlation bounds certified by rational arithmetic.")
    else:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
