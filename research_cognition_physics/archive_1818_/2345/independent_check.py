"""Exact unresolved occupancies, Bernoulli dilution and degree-dependent redshift tests."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from math import comb, factorial, sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent


def moment(stock, order):
    return sum(comb(n,order)*factorial(order) for n in stock if n >= order)


def thinned(stock, q):
    means = [F(0)]*4
    for kept in product(*(range(n+1) for n in stock)):
        weight = F(1)
        for n,k in zip(stock,kept):
            weight *= comb(n,k)*q**k*(1-q)**(n-k)
        for j in range(4):
            means[j] += weight*moment(kept,j+1)
    for j, value in enumerate(means,1):
        assert value == q**j*moment(stock,j)
    return means


def calculate():
    left,right=(1,2,1),(2,0,2)
    z=(-1,0,1)
    assert sum(left)==sum(right) and sum(n*h for n,h in zip(left,z))==sum(n*h for n,h in zip(right,z))
    unresolved=[F(moment(s,2),sum(s)) for s in (left,right)]
    shares=[F(1,4),F(1,2),F(3,4),F(1)]
    for s in (left,right,(1,3,4)):
        for q in shares:
            thinned(s,q)
    def test(coeffs):
        return [sum(F(c)*q**i for i,c in enumerate(coeffs)) for q in shares]
    def infer(data):
        a,b,c,d=data
        return 3*a-3*b+c, d-3*c+3*b-a
    for k in range(4):
        baseline,residual=infer(test([0]*k+[1]))
        assert baseline-residual == (k == 0)
        assert residual == (F(3,32) if k==3 else 0)
    assert F(1,4)*F(1,2)*F(3,4)*1==F(3,32)
    return {"round":2345,"state":"proposed diagnostic; no thinning data imported",
            "same_count_and_centroid":{"cells":[list(left),list(right)],"atoms_per_row":4,
                "same_site_ordered_pairs_per_detected_atom":list(map(str,unresolved))},
            "registered_independent_retention":list(map(str,shares)),
            "intercept_up_to_three_body_clock_shift":[3,-3,1,0],
            "next_loading_holdout":[-1,3,-3,1],
            "four_body_bias_per_cubic_gradient_coefficient":"3/32",
            "intercept_up_to_four_body_clock_shift":[4,-6,4,-1],
            "statistical_noise_gain_iid_quadratic":round(sqrt(19),9),
            "statistical_noise_gain_iid_cubic":round(sqrt(69),9),
            "equal_per_gradient_error_for_2_3e_20_mm_target_in_1e_20_units":
                [round(2.3/sqrt(19),8),round(2.3/sqrt(69),8)]}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    raw=(json.dumps(calculate(),indent=2)+"\n").encode()
    result=HERE/"independent_results.json"
    if args.check:
        assert raw==result.read_bytes()
    else:
        with result.open("xb") as fp:
            fp.write(raw)
    print("2345-independent",sha256(raw).hexdigest()[:12])
