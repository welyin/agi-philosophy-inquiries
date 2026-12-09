"""Mirrored quadrupoles surviving two equatorial probes and an off-plane holdout."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def radial(n, tensor):
    return np.einsum("...i,ij,...j->...", n, tensor, n)


def surface_motion(n, tensor, tangent_gain):
    # Spheroidal l=2 has a radial harmonic and its surface gradient.
    scalar = radial(n, tensor)
    gradient = 2 * (n @ tensor - scalar[:, None] * n)
    return scalar[:, None] * n + tangent_gain * gradient


def quadrupole(cfg):
    base = np.diag(cfg["equatorial_normalized_diagonal"]).astype(float)
    plus = base.copy()
    plus[0, 2] = plus[2, 0] = cfg["off_diagonal_xz_magnitude"]
    mirror = np.diag([1, 1, -1])
    minus = mirror @ plus @ mirror
    assert np.isclose(np.trace(plus), 0) and np.allclose(np.linalg.eigvalsh(plus), np.linalg.eigvalsh(minus))
    angles = np.linspace(0, 2 * np.pi, 513)
    equator = np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
    assert np.allclose(radial(equator, plus), np.cos(2 * angles))
    assert np.allclose(radial(equator, plus), radial(equator, minus))
    assert np.allclose(radial(np.eye(3), plus), radial(np.eye(3), minus))
    # Includes shearing and unequal in-plane dissipation, but forbids odd-in-z readout.
    dissipation = np.array([[1, 0.17, 0], [0.17, 0.6, 0], [0, 0, 1.8]])
    assert np.all(np.linalg.eigvalsh(dissipation) > 0)
    assert np.allclose(dissipation, mirror @ dissipation @ mirror)
    for tangent_gain in (0, 0.3, -0.7, 1):
        u1 = surface_motion(equator, plus, tangent_gain)
        u2 = surface_motion(equator, minus, tangent_gain)
        assert np.allclose(u1 @ mirror, u2)
        assert np.allclose(radial(u1, dissipation), radial(u2, dissipation))

    tilt = math.radians(cfg["offplane_angle_deg"])
    targets = np.array([[math.cos(tilt), 0, s * math.sin(tilt)] for s in (1, -1)])
    delta = math.radians(cfg["example_angle_error_deg"])
    # Exact for the specified 1/2 shear and the 45 degree meridian target.
    assert np.isclose(cfg["off_diagonal_xz_magnitude"], 0.5) and np.isclose(tilt, np.pi/4)
    assert 0 <= delta < np.pi/8
    strong_min = (1 + math.cos(2 * delta) - math.sin(2 * delta)) / 2
    weak_max = (1 - math.cos(2 * delta) + math.sin(2 * delta)) / 2
    angles = np.linspace(tilt - delta, tilt + delta, 3001)
    points = np.column_stack((np.cos(angles), np.zeros_like(angles), np.sin(angles)))
    assert np.isclose(np.min(abs(radial(points, plus))), strong_min)
    assert np.isclose(np.max(abs(radial(points, minus))), weak_max)
    return {
        "candidate_tensor_eigenvalues_both": np.linalg.eigvalsh(plus).tolist(),
        "square_frobenius_norm_both": float(np.sum(plus * plus)),
        "normalized_tilted_radial_plus_latitude_minus_latitude": {
            label: radial(targets, tensor).tolist()
            for label, tensor in (("plus_shear", plus), ("minus_shear", minus), ("pure_equatorial", base))
        },
        "tilt_error_minimum_strong_amplitude": strong_min,
        "tilt_error_maximum_weak_amplitude": weak_max,
        "guaranteed_gap_for_absolute_amplitude": strong_min - weak_max,
        "max_symmetric_absolute_readout_error_strict": (strong_min - weak_max) / 2
    }


def ringing(cfg):
    half_width = cfg["intrinsic_mechanical_kappa_over_2pi_Hz"] / 2
    half_width -= 2 * cfg["pump_enhanced_G_over_2pi_Hz"]**2 / cfg["magnon_kappa_over_2pi_Hz"]
    amplitude_memory_s = 1 / (2 * math.pi * half_width)
    phases = [math.pi * sweep * amplitude_memory_s**2 for sweep in cfg["slow_fast_probe_sweep_Hz_per_s"]]
    assert phases[0] < 1 < phases[1]
    return {
        "blue_detuned_effective_amplitude_half_width_Hz": half_width,
        "amplitude_memory_s": amplitude_memory_s,
        "sweep_phase_in_one_memory_time_rad_slow_fast": phases
    }


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--write", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))
    result = {"proposed_angular_test": quadrupole(cfg["alternative_model"]), "measured_scan_regimes": ringing(cfg["physical_experiment"])}
    stable = json.loads(json.dumps(result), parse_float=lambda x: round(float(x), 11))
    fixed = HERE / "independent_results.json"
    if args.write:
        fixed.write_text(json.dumps(stable, indent=2) + "\n", encoding="utf-8")
    else:
        assert stable == json.loads(fixed.read_text(encoding="utf-8"))
    print("3903 published scan and finite angular discrimination checked")


if __name__ == "__main__":
    main()
