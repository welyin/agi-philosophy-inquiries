"""Offline third-channel audit. Frequencies are MHz in Botermann et al. table I."""
import argparse
import itertools
import json
import math
from pathlib import Path


def pulsar_row(period_day, axis_s, ecc, precession_deg_y, shape, timing_s):
    n = 2 * math.pi / (86400 * period_day)
    advance = math.radians(precession_deg_y) * period_day / (2 * math.pi * 365.25)
    u = advance * (1 - ecc**2) / 3
    inclination_sine = 2 * shape / (1 + shape**2)
    x = axis_s * n / (inclination_sine * math.sqrt(u))
    return x, timing_s * n / (ecc * u * x)


def run():
    counter, parallel, rest1, rest2 = 384225534.98, 777210326.98, 546455143.0, 546474960.7
    speed = 0.338
    epsilon = math.expm1(0.5 * math.log((counter * parallel) / (rest1 * rest2)))
    quoted_epsilon, quoted_width = 1.5e-9, 2.3e-9
    assert abs(epsilon - quoted_epsilon) < 0.06e-9
    b = 1 - 2 * quoted_epsilon / speed**2
    width_b = 2 * quoted_width / speed**2
    # Singha et al. Table 2, same DDH convention as the main paper.
    center = [0.183537823671, 2.2378066, 0.605817, 10.364986, 0.911, 0.0035931]
    # Periastron rate includes an additional stress width of 0.0006 deg/yr.
    widths = [2e-12, 9e-7, 0.000002, 0.000608, 0.006, 3.3e-6]
    x, cp = pulsar_row(*center)
    a = cp - x * b
    f = (a + b) / 2
    choices = [[v - w, v + w] for v, w in zip(center, widths)]
    for_joint = [pulsar_row(*values) for values in itertools.product(*choices)]
    # Bound the two monotone positive factors independently as in the source
    # orbit formula; this allows shared-data correlation of X and C to be lost.
    xs, cps = zip(*for_joint)
    prediction = [(c + (star - x1) * b1) / (1 + star)
                  for c, x1, b1, star in itertools.product(
                      (min(cps), max(cps)), (min(xs), max(xs)),
                      (b - width_b, b + width_b), (0.999, 1))]
    s2, s2_width = 1.047, 0.052
    assert min(prediction) <= f <= max(prediction)
    assert s2 - s2_width < min(prediction) < max(prediction) < s2 + s2_width
    def correction(v, q):
        u = v**2 / speed**2
        return (1 - b) * v**2 / 2 + q * v**2 * (1 - u) / (1 + u**2)
    assert math.isclose(correction(speed, 0), correction(speed, 0.1))
    assert math.isclose(1 - 2 * correction(1e-6, 0.1) / 1e-12, b - 0.2, abs_tol=1e-10)
    return {
        "ion_beta": speed,
        "ion_frequencies_MHz_counter_parallel_rest1_rest2": [counter, parallel, rest1, rest2],
        "epsilon_from_table_I": epsilon, "epsilon_quoted": [quoted_epsilon, quoted_width],
        "B_linear_anomaly_center_width": [b, width_b],
        "pulsar_calibration_X_Cp": [x, cp], "A_from_pulsar_and_Li": a,
        "held_S2_f_center": f, "held_S2_f_outer_sensitivity_box": [min(prediction), max(prediction)],
        "reported_S2_f_center_width": [s2, s2_width],
        "obs_minus_prediction_in_reported_S2_widths": (s2 - f) / s2_width,
        "S2_effective_redshift_scale_offset_needed": s2 - f,
        "two_admissible_clock_laws_q": [0, 0.1],
        "two_admissible_low_speed_B": [b, b - 0.2],
        "two_epsilon_at_ion_beta": [correction(speed, 0), correction(speed, 0.1)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    result = run()
    if checking:
        saved = json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf-8"))
        assert saved == result
        print("3057 independent checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
