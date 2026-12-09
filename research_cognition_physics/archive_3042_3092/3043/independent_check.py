"""Independent 3043 check: measured rubidium magnetic bias and a finite-arm holdout."""
import argparse
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path


TARGET = Path(__file__).with_name("independent_results.json")
H_PLANCK = 6.62607015e-34
M_RB = 1.4431608972e-25
NU_RB = 6834682610.9
LIGHT = 299792458.0
GRAVITY = 9.81
TIME = 0.15
WAVELENGTH = 780.24e-9


def propagators(gradient, time):
    """z(t)=C z0+S v0+B a0 for z''=a0+gradient*z, entire at zero."""
    propagators_at_time = []
    for shift in (0, 1, 2):
        coefficient = time**shift / math.factorial(shift)
        total = coefficient
        for power in range(1, 20):
            k = 2 * power + shift
            coefficient *= gradient * time**2 / (k * (k - 1))
            total += coefficient
        propagators_at_time.append(total)
    return propagators_at_time


def constant_quadratic_sequence(amp):
    with localcontext() as context:
        context.prec = 65
        dec = lambda x: Decimal(str(x))
        mass, h, g, tau = map(dec, (M_RB, H_PLANCK, GRAVITY, TIME))
        height = g * tau**2 / 2
        k = dec(4 * math.pi / WAVELENGTH)
        recoil_velocity = 2 * h / (mass * dec(WAVELENGTH))
        initial_velocity = g * tau - recoil_velocity / 2
        runs = {}
        for spin in (-1, 1):
            gradient = spin * h * dec(amp) / (mass * height)
            acceleration = -g - spin * h * dec(amp) / (2 * mass)
            c1, s1, b1 = propagators(gradient, tau)
            c2, s2, b2 = propagators(gradient, 2 * tau)
            cweight = 1 - 2 * c1 + c2
            sweight = s2 - 2 * s1
            phase = k * ((initial_velocity + recoil_velocity / 2) * sweight
                         + acceleration * (b2 - 2 * b1))
            variance = k**2 * ((cweight * dec(0.0003))**2 + (sweight * dec(0.01))**2)
            runs[spin] = (-phase / (k * tau**2), (-variance / 2).exp())
        response = (runs[-1][0] - runs[1][0]) / g
        linear = 2 * h * dec(amp) / (3 * mass * g)
        return {"fraction_of_g": float(response),
                "fractional_g_correction_to_first_order": float(response - linear),
                "visibility_min": float(min(runs[-1][1], runs[1][1])),
                "recoil_velocity_m_s": float(recoil_velocity)}


def calculated():
    fraction = H_PLANCK * NU_RB / (M_RB * LIGHT**2)
    conversion = M_RB * GRAVITY / H_PLANCK
    height = GRAVITY * TIME**2 / 2
    amplitudes = [0.0, 3.0]
    active = constant_quadratic_sequence(amplitudes[1])
    flat = constant_quadratic_sequence(amplitudes[0])
    assert abs(flat["fraction_of_g"]) < 1e-40
    assert 9.35e-10 < active["fraction_of_g"] < 9.37e-10
    assert active["visibility_min"] > 0.99999999
    assert abs(active["fractional_g_correction_to_first_order"]) < 1e-22
    reading_width = 0.001  # bound on each of three independently referenced local gap changes, Hz
    map_width = 0.05  # derivative, Hz/m
    slope_width = 16 * reading_width / (3 * height) + map_width
    total = slope_width / conversion + 3.e-10 + 2.e-11
    assert active["fraction_of_g"] - total > total
    return {
        "source_published": {
            "GPS_three_Rb_clock_days": [2310, 2080, 2250],
            "reported_full_template_q_width": [0.00023, 0.00134],
            "raw_eta12_and_width": [-1.2e-10, 2.6e-10],
            "Raman_magnetic_bias_and_width": [-2.1e-10, 0.5e-10],
            "corrected_eta12_and_width": [0.9e-10, 2.7e-10],
            "equivalent_Zeeman_gap_gradient_and_width_Hz_m":
                [2.1e-10 * conversion, 0.5e-10 * conversion],
            "ordinary_stopped_clock_gradient_Hz_m": NU_RB * GRAVITY / LIGHT**2,
            "hyperfine_mass_fraction": fraction,
            "linear_G_minus_I_from_local_eta_precondition_interval":
                [-3.6e-10 / fraction, 1.8e-10 / fraction],
        },
        "independent_three_height_preparations": {
            "height_m": height, "pulse_separation_s": TIME,
            "laser_wavelength_m_model": WAVELENGTH,
            "registered_Bragg_order": 1, "rms_z_m": 0.0003, "rms_v_m_s": 0.01,
            "stationary_gap_shifts_mid_Hz": [0, amplitudes[1] * height / 4],
            "zero_field_shape": flat, "quadratic_shape": active,
            "per_read_gap_tolerance_Hz": reading_width,
            "remaining_gradient_tolerance_Hz_m": map_width,
            "spectroscopic_response_width_fraction_g": slope_width / conversion,
            "non_ideal_dynamics_bound_fraction_g": 2.e-11,
            "independent_final_mechanical_read_halfwidth_fraction_g": 3.e-10,
            "conditional_disjoint_read_intervals_fraction_g":
                [[-total, total], [active["fraction_of_g"] - total, active["fraction_of_g"] + total]],
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--check", action="store_true")
    flags.add_argument("--write", action="store_true")
    options = parser.parse_args()
    # Store twelve significant figures; cross-runtime libm variations are much smaller.
    normalized = json.loads(json.dumps(calculated()), parse_float=lambda v: float(format(float(v), ".12g")))
    if options.write:
        TARGET.write_text(json.dumps(normalized, indent=2) + "\n", encoding="utf8")
    elif normalized != json.loads(TARGET.read_text(encoding="utf8")):
        raise SystemExit("3043 independent numerical comparison failed")
    else:
        print("3043 independent finite-arm and source audit passed")
