"""Transverse optical momentum, from the printed data in two Chu et al. Letters."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

C = 299792458
PLANCK = 6.62607015e-34
HERE = Path(__file__).resolve().parent


def single_grating():
    # APS accepted manuscript, Fig. 4 printed fit, Table I, and 447 nm text.
    theta = math.radians(40)
    power_before_window = 0.345
    transmission = 0.87
    incident = transmission * power_before_window
    force = 1.14e-9
    s = math.sin(theta)
    normalized = C * force / incident
    assert s + normalized > 1 and normalized > s
    no_reverse_force = incident * s / C
    order_scale = 808 / 540
    assert [m for m in range(-4, 5) if abs(s-m*order_scale) <= 1] == [0, 1]
    lost = 0.19  # without-jar grating optical test, transported as a fraction
    lower = max(0, (normalized - lost*s - lost) / order_scale)
    upper = min(1-lost, (normalized - lost*s + lost) / order_scale)
    for first_order in (lower, upper):
        missing_moment = s*lost + first_order*order_scale - normalized
        assert math.isclose(abs(missing_moment), lost)
    return {
        "doi": "10.1103/PhysRevLett.121.063903",
        "incident_power_W": incident,
        "fitted_tangential_force_nN": force * 1e9,
        "max_no_backward_light_tangential_force_nN": no_reverse_force*1e9,
        "margin_nN": (force-no_reverse_force)*1e9,
        "opposite_tangent_outgoing_power_min_over_incident": normalized-s,
        "min_assuming_only_window_transmission_at_most_one": C*force/power_before_window - s,
        "first_order_total_fraction_conditional": [lower, upper],
        "single_order_Littrow_808_degrees": math.degrees(math.asin(808/(2*540))),
        "447nm_measured_efficiencies": [0.46, 0.99],
        "447nm_order_two_prediction_from_one": 2*0.46,
        "447nm_measured_ratio": 0.99/0.46,
    }


def double_grating():
    # Table I, all fractions are per incident power, including the unassigned part.
    orders = (-2, -1, 0, 1, 2)
    panels = {"A": [6, 773, 15, 51, 0], "B": [0, 51, 15, 773, 6]}
    specular = Fraction(107, 1000)
    missing = Fraction(48, 1000)
    wavelength_over_period = Fraction(808, 6000)
    bounds = {}
    for name, permille in panels.items():
        weights = [Fraction(i, 1000) for i in permille]
        assert sum(weights) + specular + missing == 1
        known = -sum(m*w for m, w in zip(orders, weights))*wavelength_over_period
        bounds[name] = (known-missing, known+missing)
    lower, upper = bounds["A"]
    assert bounds["B"] == (-upper, -lower) and lower > 0

    bare_period = 151.8
    power = 1.2
    # Optional small-amplitude tanh-profile calculation, not a fit to the lit period.
    width = 0.0021
    arm = 0.11
    inertia = 1.16e-5
    def period(gain):
        optical_stiffness = gain*power/(C*width)
        return 2*math.pi / math.sqrt((2*math.pi/bare_period)**2
                                     + arm**2*optical_stiffness/inertia)
    lit_period = 141.8
    return {
        "doi": "10.1103/PhysRevLett.123.244302",
        "panel_order_fractions_per_thousand": panels,
        "specular_and_missing_per_thousand": [107, 48],
        "tangential_force_over_P_div_c": {p: list(map(float,v)) for p,v in bounds.items()},
        "sufficient_edge_to_center_line_density_ratio_max": float(2*lower/upper),
        "minimum_response_for_one_panel_nN_at_1p2_W": float(lower)*power/C*1e9,
        "free_and_lit_period_s_with_printed_errors": [[bare_period,0.8],[lit_period,0.6]],
        "period_difference_s_center_and_one_width_lower": [
            bare_period-lit_period, (bare_period-0.8)-(lit_period+0.6)],
        "small_amplitude_conditional_period_s": [period(float(upper)), period(float(lower))],
        "zero_missing_moment_small_amplitude_period_s": period(float((lower+upper)/2)),
    }


def equal_energy_ports():
    period = 6e-6
    step = PLANCK/period
    # Same frequency-independent grating vector. Signs below refer to the force magnitude
    # in the direction opposite to the chosen positive diffraction order.
    for wavelength_nm in (400, 404, 408, 800, 808, 816):
        wavelength = wavelength_nm*1e-9
        for order in (1, 2):
            assert math.isclose((PLANCK/wavelength)*(order*wavelength/period),
                                order*step, rel_tol=2e-15)
    return {
        "period_m_example": period,
        "one_quantum_impulse_kg_m_per_s": step,
        "one_high_or_two_low_in_common_order_one": [step, 2*step],
        "one_high_in_order_two_or_two_low_in_order_one": [2*step, 2*step],
        "both_effective_order_error_0p2_min_mean_gap_in_steps": 1-3*0.2,
    }


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return float(format(value, ".12g")) if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded({"2018_single_grating": single_grating(),
                      "2019_double_grating": double_grating(),
                      "conditional_tree_ports": equal_energy_ports()})
    data = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode()
    target = HERE/"independent_results.json"
    if args.check:
        if data != target.read_bytes():
            raise SystemExit("2034 independent result differs")
    else:
        target.write_bytes(data)
    print("2034 independent", hashlib.sha256(data).hexdigest()[:12])

