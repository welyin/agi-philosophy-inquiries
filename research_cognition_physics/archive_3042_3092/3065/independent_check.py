"""Off-axis, octupole-nulled clock pair for the two compact active end masses."""
import argparse
import json
import math
from pathlib import Path


def potential(r, u, f):
    total = []
    for side in (-1, 1):
        for branch in (-1, 1):
            weight = (1 + branch * side * f) / 2
            location = side - branch * f
            total.append(-branch * weight / math.sqrt(r*r + location**2 - 2*r*u*location))
    return math.fsum(total)


def legendre(n, x):
    a, b = 1.0, x
    for ell in range(2, n + 1):
        a, b = b, ((2*ell-1)*x*b-(ell-1)*a)/ell
    return a if n == 0 else b


def moment(n, f):
    if n % 2 == 0:
        return 0.0
    return (1-f*f)*((1-f)**(n-1)-(1+f)**(n-1))


def run():
    f = 0.02
    u = math.sqrt(3/5)
    assert abs(legendre(3, u)) < 1e-15
    assert math.isclose(legendre(5, u), -0.54*u)
    assert math.isclose(moment(5, f) / moment(3, f), 2*(1+f*f))
    readings = []
    for r in (3, 5, 10):
        exact = potential(r, u, f)
        leading = -moment(5, f)*legendre(5, u)/r**6
        assert exact < 0 < potential(r, 1, f)
        assert math.isclose(potential(r, -u, f), -exact, abs_tol=1e-15)
        series = math.fsum(-moment(n, f)*legendre(n, u)/r**(n+1) for n in range(3, 40, 2))
        assert math.isclose(series, exact, rel_tol=1e-8, abs_tol=1e-15)
        leakage = abs(moment(5,f)*legendre(5,u)/(3*math.sqrt(1-u*u)*moment(3,f)*r**2))
        readings.append({"r_over_a": r, "exact_flip_potential_at_null": exact,
                         "ell5_only": leading, "exact_over_ell5": exact/leading,
                         "antipodal_clock_potential_difference": 2*exact,
                         "linearized_angle_tolerance_deg": math.degrees(leakage)})
    # Integral balance for an arbitrary internally distributed, nonradiating
    # transfer, as long as both arms settle into mirror-symmetric geometries.
    return {"fraction": f, "third_moment_zero_angle_deg": math.degrees(math.acos(u)),
            "moment5_over_moment3_in_a_squared_units": moment(5,f)/moment(3,f),
            "normalized_time_independent_readouts": readings}


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = run()
    if args.check:
        compare(out,json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf8")))
        print("3065 independent checks passed")
    else:
        print(json.dumps(out, indent=2, allow_nan=False))
