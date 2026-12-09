"""Check 2913 using rational moments, Taylor time series and the old wall profile."""
import argparse
import json
import math
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent


def polynomial(coefficients, x):
    return sum(v * x**i for i, v in enumerate(coefficients))


def primitive(coefficients, stop=F(1)):
    return sum(F(value, 2 * i + 2) * stop**(i + 1)
               for i, value in enumerate(coefficients))


def derivative(coefficients):
    return [i * v for i, v in enumerate(coefficients) if i]


def classify(coefficients):
    low = polynomial(coefficients, 0)
    high = 2 * polynomial(derivative(coefficients), 1)
    middle = polynomial(coefficients, F(1, 2))
    two_gap = F(4 * low - high, 24)
    three_samples = (low + 4 * middle + polynomial(coefficients, 1)) / 12
    exact = primitive(coefficients)
    return low, high, middle, exact, two_gap, three_samples


def release(coefficients, t):
    # x(0)=sqrt(.5), evolving x''=-x*P(x^2). With x=x(0)*y, y's
    # coefficient recursion is rational and can be evaluated before time sampling.
    y = [F(1), F(0)]
    for n in range(15):
        poly = [F(1)] + [F(0)] * n
        force_n = 0
        for j in range(1, 2 * len(coefficients)):
            poly = [sum(poly[i-p] * y[p] for p in range(min(i, len(y)-1) + 1))
                    for i in range(n + 1)]
            if j % 2:
                power = (j-1) // 2
                force_n -= coefficients[power] * poly[n] / 2**power
        y.append(force_n / ((n + 1) * (n + 2)))
    return float(polynomial(y, t)**2 / 2)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def calculate():
    cfg = read_json(HERE / "inputs.json")
    wall = read_json(HERE / cfg["wall"])
    wall_results = read_json(HERE / cfg["wall_results"])
    base = [F(1), F(-4), F(3)]
    cubic = [F(1), F(-3), F(1), F(1)]  # base plus u(1-u)^2
    # Monic fourth degree term vanishes at 0, .5, 1 and has zero slope at 1.
    quartic = [F(1), F(-9, 2), F(5), F(-5, 2), F(1)]
    figures = [classify(p) for p in (base, cubic, quartic)]
    raw = [list(map(str, row)) for row in figures]
    assert figures[0][0:2] == figures[1][0:2] == figures[2][0:2] == (1, 4)
    assert figures[0][2] == figures[2][2] == F(-1, 4)
    assert figures[0][3] == 0 and figures[1][3] == F(1, 24)
    assert figures[2][3] == F(-1, 240)
    assert figures[1][3] - figures[1][4] == F(math.factorial(3), 144)
    assert figures[2][5] - figures[2][3] == F(math.factorial(4), 5760)
    t = F(str(cfg["clock_step_in_inverse_k"]))
    middle_receipts = [release(p, t) for p in (base, cubic)]
    inferred = [(0.5 - value) / (0.5 * float(t*t)) for value in middle_receipts]
    limits = cfg["conditional_operating_limits"]
    eps = limits["single_u_readout_error"]
    h = float(t)
    v = limits["initial_abs_u_velocity_per_k"]
    m3t = limits["abs_u_third_derivative_per_k_cubed"]
    # From u''=u'^2/(2u)-2uP. Both polynomials satisfy |P|<=1, |P'|<=4
    # within 1e-6 of .5, with tighter |P|<=.26 there.
    delta_d = (4*eps/h**2 + 2*v/h + h*m3t/3 + .52*eps + 4*eps
               + v*v/(2*(.5-eps)))
    delta_w = (limits["abs_m0_squared_error_over_k_squared"] + 4*delta_d) / 12
    assert max(abs(e - float(row[2])) for e, row in zip(inferred, figures)) < delta_d
    assert 2*delta_w < 1/24
    # Exact scalar-source difference on the same finite preparation in the flat limit.
    old_slice_differences = []
    for row in wall_results["source_rows"]:
        u = F(str(row["u"]))
        assert math.isclose(float(4*primitive(base, u)),
                            row["flat_limit_curvature_in_8piGk2w2"])
        old_slice_differences.append(str(2 * (primitive(cubic, u) - primitive(base, u))))
    c_quarter, c_three_quarters = map(F, old_slice_differences)
    quarter_to_calibration = c_quarter / c_three_quarters
    energy_to_calibration = (figures[1][3] - figures[0][3]) / c_three_quarters
    assert (quarter_to_calibration, energy_to_calibration) == (F(67, 243), F(128, 243))
    wall_high = 1 / (1 + math.exp(-2*wall["outer_support_radius_in_wall_widths"]))
    low, high = cfg["late_step_start_u"], cfg["late_step_end_u"]
    assert wall_high < low < high < 1
    # Large registered shift may add distant extrema. At this smaller positive
    # height an integrated exp[-1/(s(1-s))] bump cannot add an extremum.
    small_height = 1e-14
    max_unit_slope = 2*math.exp(4/3)
    slope_added = small_height*max_unit_slope / (high - low)
    abs_base_slope_min = (1-high)*(3*low-1)/2
    assert slope_added < abs_base_slope_min
    k_gev = wall["wall_inverse_length_eV"] * 1e-9
    factor = 32*math.pi*(k_gev*wall["scalar_radial_vev_GeV"]/wall["planck_energy_GeV"])**2
    return {"columns": ["m0sq", "m1sq", "D", "exact_delta", "two_gaps",
                        "Simpson_with_endpoint"],
            "dimensionless_rational_rows_base_cubic_quartic": raw,
            "flat_release_series_midpoint_outputs": middle_receipts,
            "one_sided_D_estimates": inferred, "finite_D_error_bound": delta_d,
            "finite_delta_V_error_bound": delta_w,
            "old_slice_flat_3curvature_changes_in_cubic": old_slice_differences,
            "three_quarter_to_quarter_and_deltaV_coefficients": [
                str(quarter_to_calibration), str(energy_to_calibration)],
            "finite_wall_max_u_upper": wall_high,
            "independent_false_vacuum_bump_height_no_new_extrema": small_height,
            "bump_slope_upper": slope_added, "baseline_abs_slope_lower": abs_base_slope_min,
            "curvature_difference_cubic_GeV2": factor/24,
            "curvature_difference_small_bump_GeV2": factor*small_height}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    cfg = parser.parse_args()
    result = calculate()
    path = HERE / "independent_results.json"
    if cfg.check:
        assert read_json(path) == result
        print("2913 independent moment and release audit OK")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
