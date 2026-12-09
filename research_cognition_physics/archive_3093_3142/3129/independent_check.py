"""Bound the single-event inspiral memory from its angular energy distribution."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def angular_projection(angle, isotropic=False):
    mu, weights = np.polynomial.legendre.leggauss(16)
    phi = 2 * np.pi * (np.arange(64) + 0.5) / 64
    inclination = np.deg2rad(angle)
    x = (mu[:, None] * np.cos(inclination)
         + np.sqrt(1 - mu[:, None]**2) * np.sin(inclination) * np.cos(phi))
    density = (np.ones_like(x) / (4 * np.pi) if isotropic
               else 5 * (1 + 6*x*x + x**4) / (64 * np.pi))
    measure = weights[:, None] * density * (2*np.pi / len(phi))
    assert abs(measure.sum() - 1) < 2e-14
    return (measure * (1 + mu[:, None]) * np.exp(2j * phi)).sum()


def compute():
    old = Path(__file__).resolve().parents[1] / "../archive_3042_3092/3059" / "inputs.json"
    data = json.loads(old.read_text(encoding="utf-8"))
    spectrum = data["spectrum"]
    edges = spectrum["band_edges_hz"]
    integrals = np.array(spectrum["band_integrals_scaled_1e_minus45"])
    assert integrals.shape == (len(edges)-1, len(data["stations"]))
    inv_noise = sum(f**(1/3) * row.sum() for f, row in zip(edges[1:], integrals))
    chirp_mass = 1.2
    frequencies = [30., 100.]
    energy = .5 * chirp_mass * sum(
        sign * (np.pi * 4.92549095e-6 * chirp_mass * f)**(2/3)
        for sign, f in zip([-1, 1], frequencies))
    distance_m = 40.e6 * 3.08567758e16
    amplitude_scale = 2 * 1476.625 * energy / distance_m
    results = {}
    lo, hi = data["radio"]["inclination_deg"]
    for angle in [0, lo, data["radio"]["illustrative_center_deg"], hi, 90]:
        projected = angular_projection(angle)
        sini = math.sin(math.radians(angle))
        analytic = sini**2 * (18 - sini**2) / 48
        assert abs(projected - analytic) < 2e-14
        assert abs(angular_projection(angle, isotropic=True)) < 2e-14
        delta_h = amplitude_scale * analytic
        results[str(angle)] = {
            "energy_weighted_plus_projection": float(f"{analytic:.10g}"),
            "memory_step": float(f"{delta_h:.10g}"),
            "network_snr_upper_bound_in_archived_band":
                float(f"{delta_h / np.pi * np.sqrt(inv_noise*1e45):.10g}"),
        }
    return {"observer_frame_inspiral_hz": frequencies, "chirp_mass_redshifted_msun": chirp_mass,
            "assumed_luminosity_distance_mpc": 40, "radiated_mass_redshifted_msun":
                float(f"{energy:.10g}"), "inclinations_deg": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    answer = compute()
    if args.check:
        assert answer == json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf-8"))
        print("3129 independent OK")
    else:
        print(json.dumps(answer, indent=2))
