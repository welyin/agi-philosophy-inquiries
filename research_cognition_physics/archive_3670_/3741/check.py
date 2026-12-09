"""Two-rail sideband thermometry and a differential mechanical response test."""
import argparse
from bisect import bisect_left
import json
from math import exp, expm1, isclose, log, log1p, sqrt, tanh
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf8"))


def log_ratio(n):
    return log(n) - log1p(n)


def row_logs(rows, width):
    return [(p, log_ratio(n - width * err), log_ratio(n + width * err))
            for p, n, err in rows]


def feasible_gains(a, b, gamma, width):
    """Exact feasible constant K for an unspecified nondecreasing curve through both arms."""
    la = row_logs(a, width)
    lb = row_logs(b, width)
    for arm in [la, lb]:
        assert all(x[1] <= y[2] for x in arm for y in arm if x[0] <= y[0])
    lower = max(bl - gamma * au for pa, _, au in la
                for pb, bl, _ in lb if pb <= pa)
    upper = min(bu - gamma * al for pa, al, _ in la
                for pb, _, bu in lb if pa <= pb)
    return [exp(lower), exp(upper)]


def interpolation_gains(a, b, gamma):
    pb = [row[0] for row in b]
    gain = []
    for p, n, _ in a:
        right = bisect_left(pb, p)
        if right == 0 or right == len(pb):
            continue
        left = right - 1
        weight = (p - pb[left]) / (pb[right] - pb[left])
        nb = (1 - weight) * b[left][1] + weight * b[right][1]
        gain.append(exp(log_ratio(nb) - gamma * log_ratio(n)))
    return gain


def witness(a, b, gamma, width, gain):
    bounds = [(p, gamma * l + log(gain), gamma * u + log(gain))
              for p, l, u in row_logs(a, width)] + row_logs(b, width)
    picked = float("-inf")
    for p, lower, upper in sorted(bounds):
        picked = max(lower, picked)
        assert picked <= upper + 1e-13 and picked < 0, (p, picked, upper)
    return True


def calculate():
    cfg = read("inputs.json")
    instrument = read(cfg["instrument"])
    book = read(cfg["workbook_extract"])["sheets"]
    a, b = (instrument[arm] for arm in "AB")
    fa, fb = (arm["f_m_GHz"] * 1e9 for arm in (a, b))
    gamma = fb / fa
    h = cfg["h_J_s"]
    kb = cfg["kB_J_K"]

    def predicted_b(na):
        return 1 / expm1(-gamma * log_ratio(na))

    temp = lambda f, n: -1000 * h * f / (kb * log_ratio(n))
    zero = {"T_eff_mK": [temp(fa, a["n0"]), temp(fb, b["n0"])],
            "B_from_A": predicted_b(a["n0"]), "B_fitted": b["n0"], "boxes": {}}
    scans = {}
    broad = {}
    for width in cfg["widths"]:
        expected = [predicted_b(a["n0"] + sign * width * a["dn0"]) for sign in (-1, 1)]
        actual = [b["n0"] + sign * width * b["dn0"] for sign in (-1, 1)]
        zero["boxes"][str(width)] = {"expected": expected, "actual": actual,
                                    "gap": expected[0] - actual[1]}
        by_scan = {}
        for label in "bc":
            ar, br = (book[f"FigS2{label}_dev{arm}"]["data"] for arm in "AB")
            by_scan[label] = feasible_gains(ar, br, gamma, width)
            if label == "b":
                train = [ar[j] for j in cfg["train_A_rows_0_based"]]
                verify = [ar[j] for j in cfg["holdout_A_rows_0_based"]]
                upper = br[bisect_left([x[0] for x in br], train[-1][0])][0]
                lower = max(x[0] for x in br if x[0] <= verify[0][0])
                by_scan["training"] = feasible_gains(train, [x for x in br if x[0] <= upper],
                                                     gamma, width)
                by_scan["late"] = feasible_gains(verify, [x for x in br if x[0] >= lower],
                                                 gamma, width)
        lo = max(by_scan[k][0] for k in ("b", "c"))
        hi = min(by_scan[k][1] for k in ("b", "c"))
        by_scan["both"] = [lo, hi]
        if lo <= hi:
            mid = sqrt(lo * hi)
            for label in "bc":
                ar, br = (book[f"FigS2{label}_dev{arm}"]["data"] for arm in "AB")
                witness(ar, br, gamma, width, mid)
            by_scan["joint_constructive_example"] = mid
        scans[str(width)] = by_scan
    for label in "bc":
        ar, br = (book[f"FigS2{label}_dev{arm}"]["data"] for arm in "AB")
        broad[label] = interpolation_gains(ar, br, gamma)

    # An explicitly prepared mixture of coherent products, in calibrated local units.
    na, nb = a["n0"], b["n0"]
    mixed = cfg["example_cross_fraction"] * sqrt(na * nb)
    quadrature_variances = [2 * (na + nb + 1) - 4 * sign * mixed for sign in (-1, 1)]
    unit = cfg["power_example"]
    minus = 2 * (unit["A"] + unit["B"]) - unit["plus"]
    assert 0 <= minus and abs(unit["plus"] - unit["A"] - unit["B"]) <= 2 * sqrt(unit["A"] * unit["B"])
    # With a common added occupation for red and blue readouts, two differences
    # measure the residual red/blue gain without knowing the occupation step.
    delta = cfg["future_per_arm_gain_tolerance"]
    lower = (1 - delta) / (1 + delta) ** gamma
    upper = (1 + delta) / (1 - delta) ** gamma
    return {"frequency_ratio": gamma, "zero_power_fit": zero,
            "ideal_independent_gain_calibration_K_range": [lower, upper],
            "margin_over_entire_two_width_joint_upper": lower - scans["2"]["both"][1],
            "fixed_gain_ranges": scans, "linear_in_local_B_occupation_center_gains": broad,
            "conditional_common_noise_factor_using_A": 1 / tanh(-log_ratio(na) / 2),
            "ideal_phase_tagged_covariance_abs": mixed,
            "difference_variance_in_dimensionless_coordinates": quadrature_variances,
            "differential_work_in_calibration_units": minus,
            "example_fractional_error_bound_from_each_power_abs_error":
                5 * cfg["example_future_background_residual"] / minus}


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            compare(x, y)
    else:
        assert isclose(a, b, rel_tol=1e-11, abs_tol=1e-13), (a, b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = calculate()
    if parser.parse_args().check:
        compare(result, read("results.json"))
        print("3741 thermal transfer, feasible joint gain, mechanical noise and work verified")
    else:
        print(json.dumps(result, indent=2))
