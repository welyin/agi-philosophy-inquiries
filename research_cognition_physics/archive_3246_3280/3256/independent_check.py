"""One-charge dimerized plaquette: direct spectra, static derivatives and an external ring readout."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def hamiltonian(u, v, flux=0.0):
    h = np.zeros((4, 4), dtype=complex)
    for j, rate in enumerate([u, v, u, v]):
        nxt = (j + 1) % 4
        h[nxt, j] = -rate * np.exp(1j * flux / 4)
        h[j, nxt] = h[nxt, j].conjugate()
    return h


def lines(u, v, direction):
    energies, vectors = np.linalg.eigh(hamiltonian(u, v))
    dipole = np.sqrt(2.0) * np.cos(np.pi * np.arange(4) / 2 - direction)
    weights = abs(vectors[:, 1:].conj().T @ (dipole * vectors[:, 0])) ** 2
    return energies[1:] - energies[0], weights


def chi(u, v, direction, omega):
    gaps, weights = lines(u, v, direction)
    return float(np.sum(2 * weights * gaps / (gaps**2 - omega**2)))


def report(u, v):
    gaps, weights = lines(u, v, 0.0)
    bright = {}
    for delta, strength in zip(gaps, weights):
        if strength > 1e-12:
            key = f"{delta:.10g}"
            bright[key] = bright.get(key, 0.0) + float(strength)
    rate = 2 * u * v / (u + v)
    flux_stiffness = rate / 8
    step = 2e-3
    raw_stiffness = 2 * (np.linalg.eigvalsh(hamiltonian(u, v, step))[0]
                         - np.linalg.eigvalsh(hamiltonian(u, v))[0]) / step**2
    assert abs(raw_stiffness - flux_stiffness) < 4e-9
    for angle in np.linspace(0, np.pi, 19):
        mean = (chi(u, v, angle, 0) + chi(v, u, angle, 0)) / 2
        assert math.isclose(mean, 1 / rate, rel_tol=1e-12)
    frequencies = [0.0, 1.0, 1.7, 1.75, 1.8]
    values = [chi(u, v, 0.0, w) for w in frequencies]
    explicit = [2*u/(4*u*u-w*w) + 2*v/(4*v*v-w*w) for w in frequencies]
    assert np.allclose(values, explicit, rtol=2e-12, atol=1e-13)
    return {"hoppings": [u, v], "magnetic_curvature": flux_stiffness,
            "static_electric_polarizability": values[0], "static_product": values[0]*flux_stiffness,
            "dipole_lines_gap_and_total_squared_matrix_element": bright,
            "hbar_omega_over_t": frequencies, "polarizabilities_at_frequencies": values,
            "omega_squared_coefficient": (u**-3 + v**-3)/8,
            "single_ring_static_response_along_rotated_axes": [
                chi(u, v, np.pi / 4, 0), chi(u, v, -np.pi / 4, 0)]}


def positive_bridge_ring(resistances):
    # Each link supplies both its hopping and the two required endpoint self energies.
    rates = 1 / np.asarray(resistances, float)

    def matrix(flux):
        h = hamiltonian(0.0, 0.0)
        for j, rate in enumerate(rates):
            bond = np.eye(4, dtype=complex)[j]
            bond[(j + 1) % 4] = -np.exp(1j * flux / 4)
            h += rate * np.outer(bond, bond.conj())
        return h

    energies, vectors = np.linalg.eigh(matrix(0.0))
    assert abs(energies[0]) < 1e-14
    d = np.array([1.0, 1.0, -1.0, -1.0])
    weights = abs(vectors[:, 1:].conj().T @ (d * vectors[:, 0]))**2
    gaps = energies[1:] - energies[0]
    rsum = sum(resistances)
    magnetic = 1 / (2 * rsum)
    electric = (resistances[1] + resistances[3]
                - (resistances[1] - resistances[3])**2 / rsum) / 2
    step = .002
    assert abs(2*np.linalg.eigvalsh(matrix(step))[0]/step**2 - magnetic) < 5e-9
    assert math.isclose(np.sum(2*weights/gaps), electric)
    probes = [0.0, 1.0, 1.9, 1.925, 1.95]
    response = [float(np.sum(2 * weights * gaps / (gaps**2 - w**2))) for w in probes]
    return {"resistances": resistances, "magnetic_curvature": magnetic,
            "static_electric": electric,
            "levels_and_resolved_bright_weight": [
                [float(gap), float(weight)] for gap, weight in zip(gaps, weights)
                if weight > 1e-12],
            "hbar_omega_over_t": probes, "electric_response": response}


def tidy(obj):
    if isinstance(obj, dict):
        return {k: tidy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [tidy(v) for v in obj]
    return float(f"{obj:.10g}") if isinstance(obj, float) else obj


def calculate():
    uniform = report(1.0, 1.0)
    alternating = report(.75, 1.5)
    assert uniform["polarizabilities_at_frequencies"][3] > 0 > alternating["polarizabilities_at_frequencies"][3]
    changed = positive_bridge_ring([7/8, 13/8, 7/8, 5/8])
    uniform_side = [4 / (4 - w*w) for w in changed["hbar_omega_over_t"]]
    assert all(x < 0 < y for x, y in zip(changed["electric_response"][2:], uniform_side[2:]))
    h = 6.62607015e-34
    e = 1.602176634e-19
    side_m = 5.2e-6 / 4
    period_G = h / (2 * e * side_m**2) * 1e4
    return tidy({"scope": "Closed plaquettes: energies in t; dipole in independently calibrated g; dimensionless threaded phase.",
                "uniform": uniform, "alternating": alternating,
                "same_registered_electrode_onsite_link_self_energies": changed,
                "uniform_electrode_control_at_same_frequencies": uniform_side,
                "GaAs_array_primary": {"doi": "https://doi.org/10.1103/PhysRevB.65.075301",
                                       "perimeter_um": 5.2, "square_half_flux_period_G": period_G,
                                       "published_electric_period_approx_G": 12.5,
                                       "fractional_difference": 12.5 / period_G - 1,
                                       "drive_MHz_over_level_spacing_MHz": 350/1660,
                                       "loss_over_reactive_before_after_420s_illumination": [-0.2, -0.23],
                                       "inferred_diamagnetic_current_amplitude_nA": [.25, .1]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    file = HERE / "independent_results.json"
    result = calculate()
    if args.check:
        if json.loads(file.read_text(encoding="utf-8")) != result:
            raise SystemExit("3256 independent output differs")
        print("3256 independent check passed")
    else:
        file.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
