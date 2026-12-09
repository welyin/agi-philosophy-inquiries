"""Binding charge, dissociation, and the work absorbed from a returned record pulse."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def calculate(cfg):
    hbar, mass, g = (cfg[key] for key in ("hbar", "mass_reduced", "g"))
    alpha, beta = cfg["alpha"], cfg["beta"]
    kappa = mass * g / hbar**2
    binding = hbar**2 * kappa**2 / (2 * mass)
    duration = cfg["duration"]
    peak = cfg["pulse_peak"]
    drive = cfg["drive"]

    def transform(omega):
        # Exact transform of the compact window, with a removable zero at resonance.
        def rect(freq):
            arg = freq * duration / 2
            return duration * np.exp(1j * arg) * np.sinc(arg / np.pi)

        offset = 2 * np.pi / duration

        def hann(freq):
            return rect(freq) / 2 - (rect(freq + offset) + rect(freq - offset)) / 4

        return peak * (hann(omega + drive) + hann(omega - drive)) / 2

    cut = cfg["wavenumber_limit"]
    def integrate(steps):
        k = np.linspace(0, cut, steps + 1)
        gap = binding + hbar**2 * k**2 / (2 * mass)
        j2 = beta**2 * g**2 * kappa / np.pi * k**2 / (k**2 + kappa**2)
        weights = j2 * abs(transform(gap / hbar))**2 / hbar**2
        weights[[0, -1]] *= 0.5
        return np.array([weights.sum(), np.dot(weights, gap)]) * cut / steps

    coarse, fine = integrate(4096), integrate(8192)
    assert max(abs(coarse - fine)) < 2e-12
    # |transform| <= ||lambda''||_1/omega^2 on integrating twice by parts.
    deriv_bound = peak * duration * (drive**2 + 2*np.pi*drive/duration
                                     + 2*np.pi**2/duration**2)
    gap_quadratic = hbar**2 / (2 * mass)
    prefactor = beta**2 * g**2 * kappa / np.pi * deriv_bound**2 * hbar**2
    tail_p = prefactor / (gap_quadratic**4 * 7 * cut**7)
    tail_w = prefactor / (gap_quadratic**3 * 5 * cut**5)
    # Independent inverse-energy moment, k=kappa*tan(t) on full half-line.
    t = (np.arange(8192) + 0.5) * np.pi / (2 * 8192)
    k = kappa * np.tan(t)
    j2 = beta**2 * g**2 * kappa / np.pi * k**2 / (k**2 + kappa**2)
    gap = binding + gap_quadratic * k**2
    curvature = 2 * np.mean(j2 * kappa / (gap * np.cos(t)**2)) * np.pi / 2
    assert math.isclose(curvature, 2 * binding * beta**2, rel_tol=1e-12)
    equal_record = np.array([0.03, 0., -0.04])
    from_radius = np.exp(beta * equal_record) / (math.sqrt(2) * kappa)
    assert np.allclose(from_radius**2, np.exp(2*beta*equal_record)/(2*kappa**2))
    return {"binding":binding, "binding_charge_relative_to_threshold":-alpha*binding,
            "rms_radius_at_three_clamped_records":from_radius.tolist(),
            "continuum_inverse_energy_second_order":curvature,
            "energy_curvature_complete":-alpha**2*binding,
            "unassisted_leading_probability_below_cut":fine[0],
            "unassisted_leading_absorbed_work_below_cut":fine[1],
            "leading_probability_tail_upper":tail_p,"leading_work_tail_upper":tail_w,
            "dressed_all_orders_probability_after_return":0.0,
            "dressed_matter_net_work_after_return":0.0}


def verify(old, new):
    assert old.keys() == new.keys()
    for key in old:
        np.testing.assert_allclose(old[key], new[key], rtol=1e-9, atol=1e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    values = calculate(cfg)
    path = HERE / "results.json"
    if parser.parse_args().check:
        verify(json.loads(path.read_bytes()), values)
    else:
        path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf8")
