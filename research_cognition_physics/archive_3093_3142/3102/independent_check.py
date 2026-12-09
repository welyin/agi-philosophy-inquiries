"""Finite scalar-impedance slab and the measured 75 mm, 50/25/50 ohm airline."""

import argparse
import cmath
import json
import math
from pathlib import Path


OUT = Path(__file__).with_name("independent_results.json")
C = 299_792_458


def read_ports(phase, r):
    travel = cmath.exp(1j * phase)
    denominator = 1 - r**2 * travel**2
    trans = (1 - r**2) * travel / denominator
    reflection = r * (1 - travel**2) / denominator
    return trans, reflection


def results():
    length = 0.075
    t0 = 1e12 * length / C
    r = (25 - 50) / (25 + 50)
    trials = []
    for cycles in (0.25, 0.5, 0.75, 1.0):
        phase = math.tau * cycles
        t, reflected = read_ports(phase, r)
        echo_sum = sum((1 - r**2) * r**(2 * j) * cmath.exp(1j * (2*j+1) * phase)
                       for j in range(25))
        assert abs(echo_sum - t) < 1e-13
        assert abs(abs(t)**2 + abs(reflected)**2 - 1) < 1e-12
        derivative_step = 1e-5
        before = read_ports(phase - derivative_step, r)[0]
        after = read_ports(phase + derivative_step, r)[0]
        phase_slope = cmath.phase(after / before) / (2 * derivative_step)
        analytic_slope = abs(t)**2 * (1 + r**2) / (1 - r**2)
        assert abs(analytic_slope - phase_slope) < 1e-9
        trials.append({"GHz": round(C * cycles / length / 1e9, 7),
                       "transmitted_power": round(abs(t)**2, 7),
                       "group_delay_ps": round(t0 * analytic_slope, 6)})
    second_echo = -r * (1 - r**2)
    return {
        "boundary_model": {"central_length_m": length, "ohms": [50, 25, 50],
                           "air_speed_approximation_m_s": C},
        "reported_section_6_1_text_approximate": {
            "first_step": -0.333, "spacing_ps": 500, "second_plateau": -0.04},
        "model": {"first_reflected_step": round(r, 8),
                  "first_and_second_step_spacing_ps": round(2*t0, 6),
                  "second_step_increment": round(second_echo, 8),
                  "cumulative_second_plateau": round(r + second_echo, 8),
                  "transmission_front_ps": round(t0, 6),
                  "transmission_front_amplitude": round(1-r**2, 8),
                  "first_delayed_transmitted_echo_amplitude": round((1-r**2)*r**2, 8),
                  "probe_frequencies": trials},
        "intensity_and_group_delay_relation": "tau_g/(L/c) = 1.25 * |S21|^2",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = results()
    if args.check:
        if report != json.loads(OUT.read_text(encoding="utf-8")):
            raise SystemExit("3102 independent output mismatch")
        print("3102 independent checks passed")
    else:
        OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
