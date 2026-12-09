"""Matched static/propagating windows and variational free-film test."""
import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def bisect(function, left, right):
    lower_sign = function(left) > 0
    assert (function(right) > 0) != lower_sign
    for _ in range(75):
        mid = (left+right)/2
        if (function(mid) > 0) == lower_sign:
            left = mid
        else:
            right = mid
    return (left+right)/2


def membrane_ratio(ell):
    def equation(k):
        h = math.hypot(k, 1/ell)
        return math.cos(k/2)*math.tanh(h/2) - (k/h)**3 * math.sin(k/2)
    roots = [bisect(equation, 1e-10, math.pi),
             bisect(equation, 2*math.pi, 3*math.pi)]
    frequencies = [k*math.hypot(1., ell*k) for k in roots]
    return frequencies[1]/frequencies[0]


def compute(data):
    film = data["crystalline_silicon_membrane"]
    test = data["test"]
    first, delta1 = film["first_GHz"]
    third, delta3 = film["third_GHz"]
    ratio_max = (third+delta3)/(first-delta1)
    beta = bisect(lambda x: math.cos(x)-1/math.cosh(x), 2*math.pi, 2.5*math.pi)
    upper_ell = math.sqrt(12)*ratio_max/beta**2
    radius = test["bulk_r_over_membrane_d"]
    tolerance = test["minimum_scaled_static_ratio"]
    required_ell = -radius/math.log(tolerance)
    bound = beta**2*required_ell/math.sqrt(12)
    exact = membrane_ratio(required_ell)
    assert exact >= bound
    assert abs(membrane_ratio(1e-4)-3) < 1e-4
    for ell in [.02, .05, .15, .5, 1., 3., 10.]:
        assert membrane_ratio(ell) >= beta**2*ell/math.sqrt(12)
    b = test["bulk_q2_over_q1"]
    z = math.log(tolerance)**2
    frequency_floor = b*math.sqrt((z+1)/(z+1/b**2))
    w = (test["maximum_frequency_ratio_test"]/b)**2
    static_ceiling = math.exp(-math.sqrt((1-w/b**2)/(w-1)))
    return {"membrane_measured_ratio": third/first, "membrane_one_width_upper":ratio_max,
            "second_odd_biharmonic_root":beta, "upper_xi_over_d":upper_ell,
            "upper_xi_nm":upper_ell*film["thickness_nm"],
            "max_2U2r_over_Ur_at_r_d_over_3":math.exp(-radius/upper_ell),
            "needed_xi_over_d_to_match_static_ratio":required_ell,
            "free_film_ratio_lower_if_static_near_newton":bound,
            "free_film_ratio_exact_at_threshold":exact,
            "bulk_frequency_ratio_minimum_if_static_near_newton":frequency_floor,
            "bulk_scaled_static_ratio_max_if_frequency_near_linear":static_ceiling}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = compute(json.loads((ROOT/"inputs.json").read_text(encoding="utf-8")))
    result = {k:float(format(v,".10g")) for k,v in values.items()}
    path = ROOT/"results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
        print("3121 positive acoustic kernel, static window and free-film inequalities verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
