"""Signed, spatially held-out clock splitting of two conformal scalar materials."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def lowest_frequency(coeff, eps, parity, nmax=31):
    """Continuum antiperiodic cell, parity resolved, with a Galerkin error bound."""
    orders = np.arange(1, nmax + 1, 2)
    root = math.sqrt(1.0 - eps**2)
    rho = -eps / (1.0 + root)

    def harmonic(j):
        return 24 * coeff * ((j == 0).astype(float) - rho**np.abs(j) / root)

    diff = (orders[:, None] - orders[None, :]) // 2
    summed = (orders[:, None] + orders[None, :]) // 2
    matrix = np.diag(orders.astype(float)**2) + harmonic(diff) + parity * harmonic(summed)
    upper = float(np.linalg.eigvalsh(matrix)[0])
    vbound = 24 * abs(coeff * eps) / (1.0 - abs(eps))
    assert vbound < 1
    lamerr = vbound**2 / ((nmax + 2)**2 - 1.0 - 2.0*vbound)
    return math.sqrt(upper), lamerr / (2.0 * math.sqrt(1.0 - vbound))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = {}
    for sign in [1, -1]:
        x = sign / 12
        material = np.array([[0., x], [x, 0.]])
        p = np.array([1., 1.]) / math.sqrt(2.0)
        q = np.outer(p, p)
        # pi^4 r^6 <Theta O_Q> = 3 tr(XQ).
        mixed = 3 * np.trace(material @ q)
        coeff = mixed / 3
        other = -coeff
        result = {"pi4_r6_trace_tagged_scalar": round(mixed, 12),
                  "pi4_r8_trace_trace": round(216*np.trace(material @ material), 12),
                  "pi4_r6_trace_original_1": round(3*material[0, 0], 12)}
        for eps in [0.01, 0.02]:
            cos, err = lowest_frequency(coeff, eps, 1)
            sin, _ = lowest_frequency(coeff, eps, -1)
            other_cos, _ = lowest_frequency(other, eps, 1)
            other_sin, _ = lowest_frequency(other, eps, -1)
            # Both untagged parity pairs are unchanged on exchanging the two species.
            result[str(eps)] = {"cos_omega_over_vk": round(cos, 10),
                                "sin_omega_over_vk": round(sin, 10),
                                "signed_gap_over_vk": round(cos - sin, 10),
                                "first_order_signed_gap_over_vk": round(12*coeff*eps, 10),
                                "signed_gap_absolute_truncation_bound": round(2*err, 10),
                                "all_four_untagged_ascending": list(map(lambda a: round(a, 10),
                                    sorted([cos, sin, other_cos, other_sin])))}
        results[str(sign)] = result
    assert results["1"]["pi4_r8_trace_trace"] == results["-1"]["pi4_r8_trace_trace"]
    assert results["1"]["0.02"]["all_four_untagged_ascending"] == results["-1"]["0.02"]["all_four_untagged_ascending"]
    assert results["1"]["0.02"]["signed_gap_over_vk"] > 0.019
    assert results["-1"]["0.02"]["signed_gap_over_vk"] < -0.019
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == results
        print("3231 independent verified")
    else:
        path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
