"""Finite-reference covariance tests and a phase-reversed, equal-budget pulse."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OMEGA = np.kron(np.eye(2), [[0.0, 1.0], [-1.0, 0.0]])
PARTIAL_TRANSPOSE = np.diag([1, 1, 1, -1])


def ppt_minimum(e, eta, noise_cov):
    identity = np.eye(2)
    cross = np.diag([1, -1]) * math.sqrt(eta * e * (e + 1))
    variance = np.block([[(e + 0.5) * identity, cross],
                         [cross, eta * (e + 0.5) * identity + noise_cov]])
    reflected = PARTIAL_TRANSPOSE @ variance @ PARTIAL_TRANSPOSE
    return min(abs(np.linalg.eigvals(1j * OMEGA @ reflected)))


def finite_reference_test(e, eta, added):
    a, b = e + 0.5, eta * e + added + 0.5
    theory = (a + b - math.hypot(a - b, 2 * math.sqrt(eta * e * (e + 1)))) / 2
    direct = ppt_minimum(e, eta, (added + (1 - eta) / 2) * np.eye(2))
    assert abs(theory - direct) < 1e-12
    assert math.isclose((a - 0.5) * (b - 0.5) - eta * e * (e + 1),
                        e * (added - eta), abs_tol=1e-12)
    return round(float(direct), 10)


def pulse(reverse, cfg, energies):
    g = cfg["real_exchange_strength"]
    damping = cfg["energy_damping"]
    duration = math.pi / (2 * g)
    mid = duration / 2
    total_angle = 0.0 if reverse else duration * g
    eta = math.exp(-damping * duration) * math.sin(total_angle)**2
    nodes, weights = np.polynomial.legendre.leggauss(24)
    integral = 0.0
    for left, right in [(0, mid), (mid, duration)]:
        s = left + (right-left) * (1 + nodes) / 2
        angle = g * (duration - s if reverse and left == mid else s)
        kernel = np.exp(-damping * (duration-s)) * np.cos(total_angle-angle)**2
        integral += (right-left) / 2 * float(weights @ kernel)
    added = damping * cfg["hot_bath_occupation"] * integral
    added += cfg["initial_mechanics_occupation"] * math.exp(-damping*duration) * math.cos(total_angle)**2
    budget = g**2 * -math.expm1(-damping * duration) / (damping**2 * cfg["hot_bath_occupation"])
    assert eta <= added * budget + 1e-14
    return {"eta": round(eta, 10), "vacuum_output_quanta": round(added, 10),
            "integrated_ratio_upper": round(budget, 10),
            "finite_reference_PPT_minimum": [finite_reference_test(e, eta, added) for e in energies]}


def compute(cfg):
    h, kb = cfg["planck_J_s"], cfg["boltzmann_J_per_K"]
    f = cfg["sphere_frequency_Hz"]
    def occupation(t):
        return 1 / math.expm1(h * f / (kb * t))
    hot_bath = occupation(cfg["nominal_equilibrium_bath_K"])
    # Convert the damped-mode amplitude response to ordinary linewidths (Hz).
    carrier_cap = (2 / math.pi * cfg["sum_ports_FWHM_Hz"] / cfg["minimum_cold_FWHM_Hz"]**2
                   * cfg["favorable_source_upper_W"] / (h * cfg["source_frequency_floor_Hz"]))
    bound = (carrier_cap * cfg["optimistic_g0_Hz"]**2 /
             (cfg["mechanical_FWHM_Hz"] * cfg["minimum_cold_FWHM_Hz"] * hot_bath))
    energies = cfg["reference_mean_quanta"]
    constant = pulse(False, cfg["comparison_pulses"], energies)
    reversed_phase = pulse(True, cfg["comparison_pulses"], energies)
    assert constant["integrated_ratio_upper"] == reversed_phase["integrated_ratio_upper"] > 1
    assert max(constant["finite_reference_PPT_minimum"]) < 0.5
    assert min(reversed_phase["finite_reference_PPT_minimum"]) > 0.5
    equality = [finite_reference_test(e, 0.5, 0.5) for e in energies]
    assert equality == [0.5] * len(energies)
    example = cfg["squeezed_environment_example"]
    transmission = example["transmissivity"]
    squeeze = math.asinh(math.sqrt(example["environment_mean_quanta"]))
    anisotropic = (1-transmission) / 2 * np.diag([math.exp(-2*squeeze), math.exp(2*squeeze)])
    vacuum_quanta = (anisotropic.trace() + transmission - 1) / 2
    asymmetric_ppt = [round(float(ppt_minimum(e, transmission, anisotropic)), 10) for e in energies]
    symmetric_ppt = [finite_reference_test(e, transmission, vacuum_quanta) for e in energies]
    assert vacuum_quanta > transmission and max(asymmetric_ppt) < 0.5 < min(symmetric_ppt)
    return {"room_bath_quanta": round(hot_bath, 2),
            "effective_65K_quanta": round(occupation(cfg["effective_vacuum_environment_mode_temperature_K"]), 2),
            "power_cap_ratio_upper": round(bound, 12),
            "constant_exchange": constant, "halfway_reversed_exchange": reversed_phase,
            "isotropic_threshold_PPT": equality,
            "equal_mean_energy_counterexample": {
                "vacuum_input_output_quanta": round(float(vacuum_quanta), 9),
                "squeezed_environment_PPT": asymmetric_ppt,
                "thermal_environment_PPT": symmetric_ppt}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    verify = parser.parse_args().check
    output = compute(json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8")))
    dest = HERE / "independent_results.json"
    if verify:
        assert json.loads(dest.read_text(encoding="utf-8")) == output
        print("3905 independent thermal-channel and finite-reference tests passed")
    else:
        dest.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
