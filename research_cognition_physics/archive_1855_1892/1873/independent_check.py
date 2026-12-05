"""Time-domain check of the switched detector and timing degeneracy (round 1873)."""
import argparse
import hashlib
import json
import math
from decimal import Decimal as D, getcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
getcontext().prec = 76
PI = D("3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628034825")
TWO_PI = 2 * PI
EVEN_BERNOULLI = [(1, 6), (-1, 30), (1, 42), (-1, 30), (5, 66), (-691, 2730)]


def old(number, file):
    return json.loads((next(HERE.parent.parent.glob("archive_*/" + str(number))) / file).read_text(encoding="utf-8-sig"),
                      parse_float=D)


def trig(x):
    y = x % TWO_PI
    if y > PI:
        y -= TWO_PI
    c, s = D(1), y
    cs, ss = c, s
    for j in range(1, 62):
        c *= -y*y / ((2*j-1)*(2*j))
        s *= -y*y / ((2*j)*(2*j+1))
        cs += c
        ss += s
    return cs, ss


def hann_derivatives(x, order):
    """Taylor division for |integral_0^1 sin^2(pi t) exp(-ixt) dt|^2."""
    c, s = trig(x)
    cycle = [c, -s, -c, s]
    numerator = [TWO_PI**4 * (int(j == 0) - cycle[j % 4]) /
                 (2 * math.factorial(j)) for j in range(order + 1)]
    # x² (x²-b²)² expanded in powers of (argument - x)
    denominator = [sum(coeff * math.comb(degree, j) * x**(degree-j)
                       for degree, coeff in [(6, 1), (4, -2*TWO_PI**2), (2, TWO_PI**4)]
                       if degree >= j) for j in range(order + 1)]
    quotient = []
    for j, value in enumerate(numerator):
        quotient.append((value - sum(denominator[i] * quotient[j-i]
                                     for i in range(1, j + 1))) / denominator[0])
    return [val * math.factorial(j) for j, val in enumerate(quotient)]


def extra(x, T, a):
    beta = TWO_PI / a
    deriv = hann_derivatives(x, 10)
    answer = D(0)
    for j, (bn, bd) in enumerate(EVEN_BERNOULLI):
        n = 2*j+2
        zeta = D(abs(bn)) / bd * TWO_PI**n / (2*math.factorial(n))
        answer += (2*j+1)*zeta*deriv[2*j]*(T/beta)**(2*j+2)/(2*PI**2)
    r = (T/beta)**2
    # Absolute uniform covariance remainder times (integral chi)^2.
    tail = (T/2)**2 / (12*beta**2) * r**6 * (13/(1-r) + 2*r/(1-r)**2)
    return answer, tail


def inertial_bounds(x, derivative=False):
    pref = TWO_PI**4 / (4*PI**2)
    if derivative:
        # (1/2) integral_x^infty u^-6 (1-cos u) du
        middle, remainder = 1/(10*x**5), 1/x**6
    else:
        # (1/2) integral_x^infty (u-x) u^-6 (1-cos u) du
        middle, remainder = 1/(40*x**4), D(5)**5/(D(6)**6*x**5)
    return (pref*(middle-remainder),
            pref*(middle+remainder)/(1-(TWO_PI/x)**2)**2)


def line(x, T, a, coupling):
    signal, tail = extra(x, T, a)
    lo, hi = inertial_bounds(x)
    upper_shift = (signal+tail) / inertial_bounds(x, True)[0]
    lower_shift = (signal-tail) / inertial_bounds(x-upper_shift, True)[1]
    prob_lo = coupling**2 * lo
    prob_hi = coupling**2 * (hi+signal+tail)
    diff_hi = coupling**2 * (signal+tail)
    # Bound D(Ber(q)||Ber(p)) by chi-square, then apply Pinsker.
    necessary = D("1.62") * prob_lo * (1-prob_hi)/diff_hi**2
    return {"gap_times_duration": x, "inertial_F_plus_outer_bounds": [lo, hi],
            "extra_F_time_domain": signal,
            "extra_F_extended_digits_at_frozen_inputs": format(signal, ".26e"),
            "absolute_series_tail": tail,
            "relative_to_blank_outer_bounds": [(signal-tail)/hi, (signal+tail)/lo],
            "probability_half_difference": coupling**2*signal/2,
            "optimistic_independent_count_lower_at_5pct": necessary,
            "relative_duration_shortening_mimicking_signal": [lower_shift/x,
                                                               upper_shift/x]}


def clean(obj):
    if isinstance(obj, D):
        return float(format(obj, ".13g"))
    if isinstance(obj, dict):
        return {key: clean(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [clean(value) for value in obj]
    return obj


def calculate():
    action = old(1863, "results.json")["action_length_squared"]
    unit = old(1859, "inputs.json")["new_static_fixture"]["geometry_length_per_KG_energy"]
    gap = old(1871, "results.json")["local_thermometer"]["gap_KG"]
    setup = old(1871, "inputs.json")
    T, a, coupling = setup["proper_contact_duration"], D(1)/setup["radius"], D("0.001")
    x = unit*gap*T/action
    rows = [line(k*x, T, a, coupling) for k in (1, 2)]
    assert (rows[0]["relative_duration_shortening_mimicking_signal"][0] >
            rows[1]["relative_duration_shortening_mimicking_signal"][1])
    # A propagating transverse pulse between equal-R tracks.
    d = D("0.09")
    y = a*d/2
    travel = 2/a * (y + (1+y*y).sqrt()).ln()
    mirror_d = D("0.06")
    z = a*mirror_d/2
    echo = 4/a * (z+(1+z*z).sqrt()).ln()
    assert echo < 2*mirror_d < D("0.15")
    return clean({"assumptions": {"R": setup["radius"], "duration": T, "a": a,
                                  "g": coupling, "gap_KG": gap, "hbar_geometric": action,
                                  "field": "4D real free massless scalar, point monopole, Minkowski vacuum",
                                  "switch": "Hann with peak one; F per g^2 to leading order"},
                  "n1_n2": rows, "transverse_check": {"distance": d,
                  "uniform_acceleration_null_delay": travel, "inertial_null_delay": d,
                  "half_null_delay_separation": (d-travel)/2,
                  "one_clock_mirror_distance": mirror_d,
                  "same_clock_accelerated_echo": echo, "same_clock_inertial_echo": 2*mirror_d,
                  "half_echo_delay_separation": (2*mirror_d-echo)/2}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    answer = calculate()
    path = HERE / "independent_results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != answer:
            raise SystemExit("independent results differ")
    else:
        path.write_text(json.dumps(answer, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    digest = hashlib.sha256(json.dumps(answer, sort_keys=True).encode()).hexdigest()
    print("1873 independent", digest[:12])


if __name__ == "__main__":
    main()
