"""Orbit, clock, and propagation comparisons for J1757-1854 and S2."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def endpoints(measurement, extra=0.0):
    value, width = measurement
    return (value - width - extra, value + width + extra)


def orbit(period, axis, ecc, precession, shape, units):
    n = 2 * math.pi / (period * units["day_s"])
    rate = math.radians(precession) / (units["year_days"] * units["day_s"])
    u = rate * (1 - ecc**2) / (3 * n)
    sine = 2 * shape / (1 + shape**2)
    fraction = n * axis / (sine * math.sqrt(u))
    gamma = ecc * u * fraction * (1 + fraction) / n
    h3 = u**1.5 / n * fraction * shape**3
    acceleration = units["c_m_s"] * n * math.sqrt(u) * fraction / (1 - ecc)**2
    return dict(n_rad_s=n, u=u, X=fraction, gamma_s=gamma, h3_us=h3*1e6,
                pericenter_pulsar_accel_m_s2=acceleration)


def clock_line(geometry, ecc, measured_gamma):
    return measured_gamma * geometry["n_rad_s"] / (ecc * geometry["u"] * geometry["X"])


def fit(pulsar_X, pulsar_line, star_X, redshift):
    b = ((1 + star_X)*redshift - pulsar_line) / (star_X - pulsar_X)
    return pulsar_line - pulsar_X*b, b


def run():
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    p, star, units = data["J1757_1854_DDH"], data["S2_GC"], data["conventions"]
    fields = ["period_days", "projected_axis_light_s", "eccentricity",
              "periastron_deg_yr", "orthometric_shape"]
    centers = [p[key][0] for key in fields]
    center = orbit(*centers, units)
    gamma, h3, f = p["held_gamma_s"], p["held_h3_microsec"], star["combined_redshift_scale"]
    c = clock_line(center, centers[2], gamma[0])
    xs = star["central_companion_fraction"]
    a, b = fit(center["X"], c, xs, f[0])
    witness = orbit(*centers[:4], units["feasibility_witness_shape"], units)
    observed_gamma, observed_h3 = endpoints(gamma), endpoints(h3)
    assert observed_gamma[0] < witness["gamma_s"] < observed_gamma[1]
    assert observed_h3[0] < witness["h3_us"] < observed_h3[1]
    assert abs(a + center["X"]*b - c) < 1e-12
    assert abs((a + xs*b)/(1+xs) - f[0]) < 1e-12

    bounds = [endpoints(p[key]) for key in fields]
    bounds[3] = endpoints(p[fields[3]], units["periastron_correction_stress_abs_deg_yr"])
    corners, lines = [], []
    for values in itertools.product(*bounds):
        o = orbit(*values, units)
        corners.append(o)
        lines.extend(clock_line(o, values[2], g) for g in observed_gamma)
    x_box = [min(o["X"] for o in corners), max(o["X"] for o in corners)]
    c_box = [min(lines), max(lines)]
    s2_x_bounds = [star["stress_companion_fraction_min"], xs]
    fits = [fit(x, cp, xstar, fv) for x, cp, xstar, fv in
            itertools.product(x_box, c_box, s2_x_bounds, endpoints(f))]
    projection_stress = endpoints(f, star["observer_motion_projection_stress_abs_f"])
    wider = [fit(x, cp, xstar, fv) for x, cp, xstar, fv in
             itertools.product(x_box, c_box, s2_x_bounds, projection_stress)]
    def span(items):
        return [min(items), max(items)]
    zero_b = [cp/(1+xstar) for cp, xstar in itertools.product(c_box, s2_x_bounds)]
    zero_a = [cp*xstar/(x*(1+xstar)) for cp, x, xstar in
              itertools.product(c_box, x_box, s2_x_bounds)]
    # Only X and the clock line use the endpoint extremum argument in proof.md.
    return {
        "central_pulsar_calibration_and_predictions": center,
        "observed_gamma_s_box": observed_gamma,
        "observed_h3_us_box": observed_h3,
        "central_prediction_minus_readout_gamma_us": (center["gamma_s"]-gamma[0])*1e6,
        "central_prediction_minus_readout_h3_us": center["h3_us"]-h3[0],
        "same_source_joint_box_witness": {
            "shape": units["feasibility_witness_shape"],
            "gamma_s": witness["gamma_s"], "h3_us": witness["h3_us"]},
        "pulsar_X_stress_box": x_box,
        "pulsar_clock_line_A_plus_XB": c,
        "pulsar_clock_line_stress_box": c_box,
        "two_system_response_matrix_determinant": xs-center["X"],
        "A_gravitational_central": a, "B_kinematic_central": b,
        "A_stress_box": span([v[0] for v in fits]),
        "B_stress_box": span([v[1] for v in fits]),
        "S2_extra_projection_stress_f_box": projection_stress,
        "A_with_extra_projection_stress_box": span([v[0] for v in wider]),
        "B_with_extra_projection_stress_box": span([v[1] for v in wider]),
        "S2_redshift_scale_observed_box": endpoints(f),
        "S2_redshift_pred_given_pulsar_if_B_zero": span(zero_b),
        "S2_redshift_pred_given_pulsar_if_A_zero": span(zero_a)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = json.loads(json.dumps(run()))
    if args.check:
        saved = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        if saved.keys() != result.keys():
            raise ValueError("Result keys changed")
        def compare(left, right):
            if isinstance(left, dict):
                return left.keys() == right.keys() and all(compare(v, right[k]) for k, v in left.items())
            if isinstance(left, list):
                return len(left) == len(right) and all(compare(x, y) for x, y in zip(left, right))
            return math.isclose(left, right, rel_tol=2e-12, abs_tol=1e-17)
        if not compare(result, saved):
            raise ValueError("Stored values disagree with this computation")
        print("3057 binary-pulsar and S2 cross-readout checks passed")
    else:
        print(json.dumps(result, indent=2))
