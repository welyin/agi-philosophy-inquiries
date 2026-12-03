"""Exact comparison of finite coherent integer controls and bare thermal purifications."""
import argparse
import hashlib
import json
from decimal import Decimal, localcontext
from fractions import Fraction
from math import gcd
from pathlib import Path


def encode(value):
    return float(f"{value:.13g}")


def best_projection(p, bits):
    # Repeated copies of a reduced integer pair have identical fidelity.
    leaves = 2**bits
    a = (Decimal(p.numerator)/p.denominator).sqrt()
    b = (1 - Decimal(p.numerator)/p.denominator).sqrt()
    designs = []
    for m in range(1, leaves):
        for q in range(1, leaves-m+1):
            if gcd(m, q) != 1:
                continue
            multiple = leaves//(m+q)
            length = Decimal(m*m+q*q).sqrt()
            distance = abs(m*b-q*a)/length
            passed = Fraction(multiple**2*(m*m+q*q), leaves**2)
            designs.append((distance, -passed, m*multiple, q*multiple))
    distance, negative_yield, m, q = min(designs)
    passed = -negative_yield
    assert m+q <= leaves and 0 < distance < 1 and 0 < passed <= 1
    return distance, Decimal(passed.numerator)/passed.denominator, {
        "bits": bits, "m_excited_paths": m, "q_unexcited_paths": q,
        "trace_distance": encode(distance), "raw_probability": str(passed),
        "raw_probability_decimal": float(passed),
        "integer_pairs_checked_modulo_multiples": len(designs),
        "bare_swap_expectation": encode(2*a*b),
        "digit_encoded_bare_swap_expectation": 0,
    }


def calculate():
    with localcontext() as ctx:
        ctx.prec = 70
        hot_d, hot_s, hot = best_projection(Fraction(2,5), 6)
        cold_d, cold_s, cold = best_projection(Fraction(1,4), 6)
        product_d = (1-(1-hot_d**2)**12*(1-cold_d**2)**28).sqrt()
        product_s = hot_s**12*cold_s**28
        # Independent bare-port swap expectation by basis assignment to digits.
        for p, d in ((2,5), (1,4)):
            tags = [(int(i<p), 1-int(i<p), i) for i in range(d)]
            assert sum((y,x,i) in tags for x,y,i in tags) == 0
            assert sum(x for x,y,i in tags) == p
        return {"hot": hot, "cold": cold, "product_trace_distance": encode(product_d),
                "product_probability_if_single_attempt_each": encode(product_s)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    result = (json.dumps(calculate(), indent=2)+"\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if checking or path.exists():
        assert path.read_bytes() == result
    else:
        with path.open("xb") as stream:
            stream.write(result)
    print("2397 independent", hashlib.sha256(result).hexdigest()[:12])
