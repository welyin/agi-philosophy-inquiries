"""Predict the held-out inverse strong coupling by downward one-loop threshold sums."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TAU = 2 * math.pi


def read(path):
    return json.loads((ROOT / path).read_bytes())


def accumulated(low_scale, spectrum, u, sextet, portal, radius):
    """A_low - A_X, including the inverse of the upward scheme jump."""
    stop = radius * u
    sm = (4.1, -19 / 6, -7)
    susy = (6.6, 1, -3)
    adj = (0, 2, 3)
    colored = (0.4, 0, 1)
    thresholds = [(spectrum["soft_GeV"], [s - b for s, b in zip(susy, sm)])]
    for name, charge in (("colored", colored), ("weak", tuple(1 - x for x in colored))):
        for spin, weight in (("fermions", 2 / 3), ("scalars", 1 / 3)):
            for pole in spectrum[f"{name}_{spin}_GeV"]:
                thresholds.append((pole, [weight * x for x in charge]))
    thresholds.extend([
        (1e13, (3.6, 4, 0)), (sextet, (3.2, 0, 5)),
        (u, (0.2, 3, 2)), (u, colored), (u / radius**2, adj),
        (portal, (1 / 15, 0, 1 / 6)),
    ])
    assert all(low_scale < pole <= stop for pole, _ in thresholds)
    return [math.fsum([sm[i] * math.log(stop / low_scale),
                       adj[i] / 6,
                       *(step[i] * math.log(stop / mass) for mass, step in thresholds)]) / TAU
            for i in range(3)]


def solve_bracket(func, left, right):
    assert func(left) * func(right) < 0
    for _ in range(70):
        middle = (left + right) / 2
        if func(middle) == 0:
            return middle
        if func(middle) * func(left) > 0:
            left = middle
        else:
            right = middle
    return (left + right) / 2


def compute():
    prior = read("archive_2824_2842/2841/results.json")
    prior_audit = read("archive_2824_2842/2841/independent_results.json")
    ew = read("archive_1364_1409/1369/inputs.json")
    spectrum = read("archive_1675_1708/1698/results.json")["shared_witness"]
    radius = 6.5
    old = prior["threshold_rows"]["complex_scalar"]["6.5"]["1e-06"]
    sextet, portal = old["M6"], old["Mc"]
    start = ew["mu_ref_GeV"]
    a1, a2 = [4 * math.pi / ew[k][0]**2 for k in ("g1_GUT", "g2")]

    def predict(m6, mc, first=a1, second=a2):
        def difference(logu):
            g = accumulated(start, spectrum, math.exp(logu), m6, mc, radius)
            return (first - g[0]) - (second - g[1])
        u = math.exp(solve_bracket(difference, math.log(5e14), math.log(3e15)))
        g = accumulated(start, spectrum, u, m6, mc, radius)
        common = second - g[1]
        return {"u": u, "inverse_unified": common, "inverse_strong": common + g[2]}

    central = predict(sextet, portal)
    low = read("archive_1753_1782/1769/inputs.json")
    matching = math.log(low["top_MS_matching_GeV"][0] / start) / (3 * math.pi)
    old_alpha = low["strong_lattice_5f"]["ALPHA_2026"][0]
    assert abs(central["inverse_strong"] - matching - 1 / old_alpha) < 4e-9
    assert abs(central["u"] / old["U"] - 1) < 1e-9

    def derivative(up, down, step):
        return (up["inverse_strong"] - down["inverse_strong"]) / (2 * step)
    dx = 0.01
    d6 = derivative(predict(sextet * math.exp(dx), portal),
                    predict(sextet * math.exp(-dx), portal), dx)
    dc = derivative(predict(sextet, portal * math.exp(dx)),
                    predict(sextet, portal * math.exp(-dx)), dx)
    d1 = derivative(predict(sextet, portal, a1 + dx, a2),
                    predict(sextet, portal, a1 - dx, a2), dx)
    d2 = derivative(predict(sextet, portal, a1, a2 + dx),
                    predict(sextet, portal, a1, a2 - dx), dx)
    k = 1 / 6
    ratio = (3 - k) / (8.4 + 0.4 * k)
    expected = [-(5 + 3.2 * ratio) / TAU, -(k + 0.4 * k * ratio) / TAU,
                -ratio, 1 + ratio]
    for value, exact in zip((d6, dc, d1, d2), expected):
        assert abs(value - exact) < 2e-11

    measured_inputs = []
    for sign in (-1, 1):
        shifted = sextet * math.exp(sign * dx)
        point = predict(shifted, portal)
        measured_inputs.append(dict(m6=shifted, **point,
                                    alpha_5f=1 / (point["inverse_strong"] - matching)))
    # Independent best/worst signed box. 1% is a hypothetical mass resolution.
    errors = []
    for name in ("g1_GUT", "g2"):
        center, width = ew[name]
        errors.append(max(abs(4 * math.pi / (center + s * width)**2 -
                              4 * math.pi / center**2) for s in (-1, 1)))
    inv_err = abs(d6) * dx + abs(dc) * dx + abs(d1) * errors[0] + abs(d2) * errors[1]
    electron = next(v for v in prior_audit["run_from_low_boundary"].values()
                    if abs(v["X_GeV"] / old["MX"] - 1) < 1e-8
                    and abs(v["Mc_GeV"] / portal - 1) < 1e-8
                    and abs(v["M6_GeV"] / sextet - 1) < 1e-8)
    assert electron["boxed_combined_rate_upper"] < 1
    new_ports = predict(1.34e14, 1.10e10)
    return {"central": central, "independent_rounded_poles": new_ports,
            "rounded_poles_five_flavor_alpha": 1 / (new_ports["inverse_strong"] - matching),
            "fixed_portal_two_sextet_choices": measured_inputs,
            "inverse_strong_derivatives_lnM6_lnMc_A1_A2": [d6, dc, d1, d2],
            "inverse_strong_error_box_EW_two_logpoles_0p01": inv_err,
            "baseline_five_flavor_closed_interval_with_fixed_scheme":
                [1 / (1 / old_alpha + inv_err), 1 / (1 / old_alpha - inv_err)],
            "old_electron_error_box_upper": electron["boxed_combined_rate_upper"]}


def equal(left, right):
    if isinstance(right, dict):
        return left.keys() == right.keys() and all(equal(left[k], v) for k, v in right.items())
    if isinstance(right, list):
        return len(left) == len(right) and all(equal(x, y) for x, y in zip(left, right))
    return math.isclose(left, right, rel_tol=4e-9, abs_tol=1e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = compute()
    if parser.parse_args().check:
        assert equal(result, json.loads((HERE / "independent_results.json").read_bytes()))
        print("2910 downward thresholds, mass sensitivity and EW holdout passed")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
