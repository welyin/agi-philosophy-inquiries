"""Five independently loaded square rings: static compensation, finite-frequency test."""
import argparse
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
STORED = BASE / "independent_results.json"


def static_axial_hop(a, b, n, t, m):
    e = 1 - a * n / t
    mt = 1 + b * n * t
    az = 1 - 2 * a * n / t
    linear = e - a * b * m**2 - mt * az
    return (-linear + np.sqrt(linear**2 + 4 * e * b * a * m**2)) / (2 * e * b * m)


def ring_electric_spectrum(t, w):
    shift = np.roll(np.eye(4), 1, axis=0)
    energy, basis = np.linalg.eigh(-t * (shift + shift.T))
    gaps = energy[1:] - energy[0]
    probes = np.array([[1, 1, -1, -1], [-1, 1, 1, -1]])
    transitions = (probes * basis[:, 0]) @ basis[:, 1:]
    weights = 2 * gaps / (gaps**2 - w**2)
    chi = (transitions * weights) @ transitions.T
    assert np.allclose(chi, np.eye(2) / (t * (1 - (w / (2*t))**2)))
    assert np.linalg.norm((shift - shift.T) @ basis[:, 0]) < 1e-12
    return chi[0, 0]


def material(hops, counts, a, b, w):
    strengths = np.array([n * ring_electric_spectrum(t, w) for t, n in zip(hops, counts)])
    electric = 1 - a * (sum(strengths) - strengths)
    magnetic = 1 + b * counts * hops
    return electric, magnetic


def speeds(electric, magnetic, direction):
    x, y, z = np.asarray(direction) / np.linalg.norm(direction)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    sq = np.diag(np.sqrt(electric))
    spectrum = np.linalg.eigvalsh(-sq @ cross @ np.diag(magnetic) @ cross @ sq)
    assert abs(spectrum[0]) < 1e-12
    return np.sqrt(spectrum[1:])


def results():
    original = json.loads((BASE.parent / "3256" / "inputs.json").read_text(encoding="utf-8"))
    a = original["electrode_charge"]**2
    b = original["flux_phase"]**2 / 8
    counts = np.array([2, 2, 1])
    axial = static_axial_hop(a, b, 2, 24., 1)
    hops = np.array([24., 24., axial])
    electric, magnetic = material(hops, counts, a, b, 0)
    assert np.ptp(magnetic / electric) < 1e-13
    static_rows = {}
    for angle in (0, 30, 45, 60, 90):
        theta = np.deg2rad(angle)
        values = speeds(electric, magnetic, (np.sin(theta), 0, np.cos(theta)))
        assert np.ptp(values) < 1e-12
        static_rows[str(angle)] = round(float(values.mean()), 10)
    finite = {}
    for omega in (0, 3, 6, 12, 24):
        values = speeds(*material(hops, counts, a, b, omega), (1, 0, 0))
        fast, slow = float(values[1]), float(values[0])
        finite[str(omega)] = {
            "slow": round(slow, 10), "fast": round(fast, 10),
            "phase_lag_deg_for_100_bare_wavelengths": round(36000*(1/slow - 1/fast), 8),
        }
    stretch = 0.71
    return {
        "counts": counts.tolist(), "hops": hops.round(10).tolist(),
        "a": round(a, 10), "b": round(b, 10),
        "static_A": electric.round(10).tolist(), "static_M": magnetic.round(10).tolist(),
        "static_speed_by_degrees_from_z": static_rows,
        "x_propagation_fixed_frequency": finite,
        "Luo_effective_tensor_example_kz_over_k0_at_45deg_external": round(stretch / np.sqrt(2), 8),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = results()
    if args.check:
        assert data == json.loads(STORED.read_text(encoding="utf-8"))
        print("3257 independent OK")
    else:
        STORED.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
