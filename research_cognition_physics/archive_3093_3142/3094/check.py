"""Static response and mass resolution of a pair of free Maxwell fields in four dimensions."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def even_integral(power, denominator):
    """Integral of u^(2p)/(1+u^2)^n on the real line, divided by pi."""
    other = denominator - power - 1
    numerator = math.factorial(2 * power) * math.factorial(2 * other)
    divisor = 4**(denominator - 1) * math.factorial(power) * math.factorial(other) * math.factorial(denominator - 1)
    return Fraction(numerator, divisor)


def run(cfg):
    assert cfg["dimension"] == 4 and cfg["two_independent_free_maxwell_fields"]
    coefficient = (even_integral(0, 6) - 2 * even_integral(1, 6)
                   + even_integral(2, 6) - even_integral(0, 4) / 4)
    nodes, weights = np.polynomial.legendre.leggauss(80)
    angle = nodes * (math.pi / 2)
    u = np.tan(angle)
    contraction = (1 - 2 * u**2 / (1 + u**2))**2 - 0.25
    integrand = contraction / (1 + u**2)**3  # includes the secant-squared Jacobian
    numerical = float(weights @ integrand * math.pi / 2)
    assert math.isclose(numerical, math.pi * float(coefficient), rel_tol=5e-14)
    ratio = np.array(cfg["relative_distances"], dtype=float)
    fraction = cfg["mixed_model_pole_fraction_at_first_distance"]
    scaled = fraction + (1 - fraction) * ratio**(-6)
    inferred = (64 * scaled[1] - 1) / 63
    third = inferred + (1 - inferred) / 3**6
    assert math.isclose(third, scaled[2])
    delta = cfg["energy_resolution_eV"]
    energy = cfg["equal_particle_energy_eV"]
    return {"time_integral_over_pi": str(coefficient), "time_integral_over_C_at_unit_distance": numerical,
            "cross_stress_potential_ratios": [float(x) for x in ratio**(-7)],
            "cross_stress_force_ratios": [float(x) for x in ratio**(-8)],
            "simple_pole_force_ratios": [float(x) for x in ratio**(-2)],
            "scaled_potential_first_two_mixed": list(map(float, scaled[:2])),
            "inferred_pole_fraction_within_two_term_family": inferred,
            "held_out_third_scaled_potential_ratio": third,
            "light_mass_times_distance_within_plateau_tolerance": -math.log1p(-cfg["designed_fractional_plateau_tolerance"]),
            "isotropic_pair_fraction_below_resolution": min(1., delta**2 / (4 * energy**2))}


def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
