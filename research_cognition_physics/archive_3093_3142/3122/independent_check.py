"""Soft optic mode windows and inversion-even sources. No fitted source strength."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def force_radius():
    lo, hi = 0.0, 2.0
    for _ in range(60):
        x = (lo + hi) / 2
        if (1 + x) * math.exp(-x) > 0.9:
            lo = x
        else:
            hi = x
    return (lo + hi) / 2


def compute():
    hbar = 6.62607015e-34 / (2 * math.pi)
    boltzmann = 1.380649e-23
    cutoff = 1.3  # nm^-1, Rowley et al. supplementary table I.
    samples = {}
    for name, gap_kelvin, speed in [("SrTiO3", 24, 8100), ("KTaO3", 36, 5700)]:
        corr_nm = 1e9 * hbar * speed / (boltzmann * gap_kelvin)
        kmin = 3 / corr_nm
        samples[name] = {
            "input_gap_K": gap_kelvin, "input_velocity_m_s": speed,
            "static_length_nm": round(corr_nm, 8),
            "relative_kernel_deficit_at_cutoff": round(1 / (1 + (corr_nm * cutoff) ** 2), 8),
            "minimum_k_for_10_percent_per_nm": round(kmin, 8),
            "part_of_registered_band_meets_test": kmin <= cutoff,
            "max_spacing_change_nm_at_10_percent_after_one_potential_calibration": round(-math.log(.9) * corr_nm, 8),
            "force_10_percent_radius_nm_against_same_normalization": round(force_radius() * corr_nm, 8),
        }
    # In the isotropic model a localized scalar-gradient source is longitudinal
    # in Fourier space. A polar force independent of k can reach the soft TO.
    direction = np.array([1., 2., 3.]) / math.sqrt(14)
    transverse = np.eye(3) - np.outer(direction, direction)
    polar = np.array([1., 0., 0.])
    assert np.linalg.norm(transverse @ direction) < 1e-14
    polar_weight = float(polar @ transverse @ polar)
    assert math.isclose(polar_weight, 13 / 14)
    # G(P,u)= (a+g*u)*P²/2+b*P⁴/4-E*P; choose E so P0 is the given root.
    # Rows use design units, not an empirical polarization or electrostriction.
    a, g, b = 1., .5, 2.
    source_tests = []
    for p0 in (-.5, 0., .5):
        e = a * p0 + b * p0**3
        hess = a + 3 * b * p0**2
        slope = -g * p0 / hess
        eta = 1e-4

        def root(strain):
            p = p0
            for _ in range(6):
                p -= ((a + g * strain) * p + b * p**3 - e) / (a + g * strain + 3 * b * p**2)
            return p

        fd = (root(eta) - root(-eta)) / (2 * eta)
        assert math.isclose(slope, fd, abs_tol=1e-9)
        source_tests.append({"background_P": p0, "electric_bias": e, "volume_to_polar_response": slope})
    return {"source_doi": "10.1038/nphys2924", "input_cutoff_per_nm": cutoff, "materials": samples,
            "isotropic_projection_gradient_TO_weight": 0, "polar_x_TO_weight_for_k123": round(polar_weight, 8),
            "local_bias_source_cases_design_only": source_tests}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = Path(__file__).with_name("independent_results.json")
    results = compute()
    if args.check:
        if json.loads(target.read_text(encoding="utf-8")) != results:
            raise SystemExit("3122 independent result mismatch")
        print("3122 independent check OK")
    else:
        target.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
