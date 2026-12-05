"""A rational signed receipt witness for deterministic finite-copy midpoint error."""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path

ZERO, ONE = (F(0), F(0)), (F(1), F(0))


def add(z, w):
    return z[0]+w[0], z[1]+w[1]


def mul(z, w):
    return z[0]*w[0]-z[1]*w[1], z[0]*w[1]+z[1]*w[0]


def negative(z):
    return -z[0], -z[1]


def power(z, n):
    if n < 0:
        return power((z[0], -z[1]), -n)
    out = ONE
    for _ in range(n):
        out = mul(out, z)
    return out


def at(coefficients, z):
    answer = ZERO
    for coefficient in reversed(coefficients):
        answer = add(mul(answer, z), coefficient)
    return answer


def certificate(copies, ratio_numerator):
    degree = 2*copies+1
    r = F(ratio_numerator, 8*degree)
    q = ((1-r*r)/(1+r*r), 2*r/(1+r*r))  # q=e^(ih/2), h=4 arctan r
    z = mul(q, q)
    poly = [ONE]
    for k in range(-copies, copies+1):
        root = power(z, k)
        next_poly = [ZERO for _ in range(len(poly)+1)]
        for j, c in enumerate(poly):
            next_poly[j] = add(next_poly[j], mul(negative(root), c))
            next_poly[j+1] = add(next_poly[j+1], c)
        poly = next_poly
    assert len(poly) == degree+1 and all(c[1] == 0 for c in poly)
    assert all(at(poly, power(z, k)) == ZERO for k in range(-copies, copies+1))
    residual = at(poly, q)
    assert residual != ZERO
    norm = sum(abs(c[0]) for c in poly)
    axis = max(range(2), key=lambda k: abs(residual[k]))
    # Verify using actual full-rank ququant S^3 preparations and an original effect.
    actual = [F(1, 2)+F(3,25)*power(q,j)[axis] for j in range(degree+1)]
    loss = abs(sum(poly[j][0]*actual[j] for j in range(degree+1)))/norm
    assert loss == F(3, 25)*abs(residual[axis])/norm and loss > 0
    return {"copies":copies, "nodes":degree+1, "tan_h_over_4":str(r),
            "signed_probe_axis":("cos","sin")[axis],
            "integer_frequencies_cancelled_exactly":degree,
            "positive_lower_bound": format(float(loss), ".12g"),
            "exact_bound_fraction":str(loss)}


def run():
    return {"round":2717, "independent":"signed deterministic finite-error witnesses on the original five-level example",
            "uses_only_exact_fraction_equalities":True,
            "rows":[certificate(n, m) for n in (1,2,3,5) for m in (1,2)],
            "scope":"for each fixed deterministic N-copy contract, a nonzero error for one of the original two signed probes on a finite small arc"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    data = json.dumps(run(), ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if path.read_text(encoding="utf-8") != data:
            raise SystemExit("independent result differs")
    else:
        path.write_text(data, encoding="utf-8", newline="\n")
    print("2717 independent results verified" if args.check else "2717 independent results written")
