"""One complete passage drives a quantum support without observing the load."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def moment_bounds(cfg, duration):
    """State-norm error after clipping the force arm and bounding the rotor below."""
    mass, coupling = cfg["mass"], cfg["force_slope"]
    limit, energy = cfg["max_position_in_linear_contact"], cfg["energy_limit"]
    sigma = cfg["sigma_position"]
    largest_mean = coupling * energy * duration**2 / mass
    largest_width = math.hypot(sigma, duration / (2 * sigma * mass))
    z = (limit - largest_mean) / largest_width
    assert z > 0
    gaussian_density = math.exp(-z**2 / 2) / math.sqrt(2 * math.pi)
    tail_moment = 2 * z * gaussian_density + math.erfc(z / math.sqrt(2))
    clip_error = 2 * coupling * energy * duration * largest_width * math.sqrt(tail_moment)
    deriv = energy * (0.5 + coupling * limit)
    source_deriv = 1 / math.sqrt(3)
    rotor_error = (
        duration * source_deriv
        + duration**2 * deriv * (2 * source_deriv + 1) / 2
        + duration**3 * deriv**2 / 3
    ) / (2 * cfg["rotor_inertia"])
    return {"position_tail_in_standard_deviations": z, "clip_error": clip_error,
            "positive_rotor_error": rotor_error, "joint_state_norm_error": rotor_error + clip_error}


def compute(cfg):
    carrier = json.loads((HERE / cfg["carrier"]).read_bytes())
    clocks = json.loads((HERE / cfg["other_clock"]).read_bytes())
    assert max(clocks["three_spin_excitations"]) + clocks["dimer_gap"] == cfg["energy_limit"]
    t = carrier["ring_length"] / carrier["velocity"]
    fbar = carrier["mean_profile"]
    np.testing.assert_allclose([t, fbar], [2 * np.pi, 0.75])
    m, k, sq = cfg["mass"], cfg["force_slope"], cfg["sigma_position"]
    sp = 1 / (2 * sq)
    y = np.arange(cfg["angular_samples"]) * 2 * np.pi / cfg["angular_samples"]
    density = (1 + np.cos(y))**2
    density /= density.sum()
    b = t**2 / 2 - t * np.cos(y)
    c = t**3 / 6 + 2 * t * np.sin(y) - t * np.cos(y)**2 - t / 2
    np.testing.assert_allclose(density @ np.cos(y), 2/3)
    # Independent midpoint summation of the two nested force integrals at four phases.
    steps = 8192
    dt = t / steps
    times = (np.arange(steps) + 0.5) * dt
    for j in (0, 106, 1371, 3030):
        w = 1 + np.sin(y[j] + times)
        prior_w = np.cumsum(w) - w
        prior_tw = np.cumsum(w * times) - w * times
        np.testing.assert_allclose([dt * (w @ times), dt**2 * (w @ (times * prior_w - prior_tw))],
                                   [b[j], c[j]], atol=2e-6, rtol=0)
    out = {}
    for e in cfg["loads"]:
        kick = -k * e * t
        pos = -k * e * (t**2 / 2 + t * np.cos(y)) / m
        gain = kick**2 / (2 * m)
        potential_change = float(density @ (e * k * (1 + np.sin(y)) * pos))
        carrier_change = (2/3) * k**2 * e**2 * t / m
        assert abs(gain + potential_change + carrier_change) < 2e-13
        # Joint Ramsey readout relative to the zero-energy branch; rotate out the known zero-strain time.
        exponent = 1j * k**2 * e**2 * c / (2 * m) - (k * e)**2 * (t**2 * sq**2 + b**2 * sp**2 / m**2) / 2
        coherence = density @ np.exp(exponent)
        moving_yplus = (1 + coherence.imag) / 2
        out[str(e)] = {"support_momentum_change": kick, "negative_momentum_probability": .5*math.erfc(kick/(sp*math.sqrt(2))),
                       "support_position_change": float(density @ pos), "support_kinetic_gain": gain,
                       "interaction_energy_change": potential_change, "angular_energy_change": carrier_change,
                       "clock_coherence_real": float(coherence.real), "clock_coherence_imag": float(coherence.imag),
                       "phase_compensated_yplus": float(moving_yplus),
                       "fixed_support_xplus": (1 + math.exp(-(k*e*t*sq)**2/2)) / 2,
                       "mobile_support_xplus": float((1 + coherence.real)/2)}
    bounds = moment_bounds(cfg, t)
    tail = math.erfc(bounds["position_tail_in_standard_deviations"] / math.sqrt(2))
    max_force = 2 * k * cfg["energy_limit"]
    # Ehrenfest with the bounded force in the saturated arm controls the mean impulse.
    bounds["mean_impulse_error"] = max_force * t * (2 * bounds["joint_state_norm_error"] + tail)
    halfwidth = cfg["readout_absolute_halfwidth"] + bounds["joint_state_norm_error"]
    top = out[str(cfg["energy_limit"])]
    assert abs(top["fixed_support_xplus"] - top["mobile_support_xplus"]) > 2 * halfwidth
    assert top["negative_momentum_probability"] - 0.5 > 2 * halfwidth
    return {"loads": out, "bounded_positive_realization": bounds, "probability_budget": halfwidth}


def compare(found, expected):
    if isinstance(found, dict):
        assert found.keys() == expected.keys()
        for key, value in found.items():
            compare(value, expected[key])
    else:
        np.testing.assert_allclose(found, expected, rtol=2e-9, atol=3e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    options = parser.parse_args()
    results = compute(json.loads((HERE / "inputs.json").read_bytes()))
    if options.write:
        with (HERE / "results.json").open("x", encoding="utf8") as result_file:
            result_file.write(json.dumps(results, indent=2, allow_nan=False) + "\n")
    else:
        compare(results, json.loads((HERE / "results.json").read_bytes()))
        print("3010: autonomous momentum, source energy and partner readouts verified")
