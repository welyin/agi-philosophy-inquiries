"""Finite-window outgoing energy and angular momentum of two coherent m=2 modes."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def fractional_flux(frequency, damping, helical_rate):
    omega = 2 * math.pi * frequency
    return 1 - helical_rate * omega / (omega**2 + damping**2)


def extremal_flux(slopes, helical_rate, seconds):
    powers = slopes[:, None].conj() + slopes[None, :]
    overlap = np.expm1(powers * seconds) / powers
    energy = slopes[:, None].conj() * slopes[None, :] * overlap
    action = (slopes[:, None].conj() - slopes[None, :]) * overlap / (2j)
    helical = energy - helical_rate * action
    chol = np.linalg.cholesky(energy)
    inverse = np.linalg.solve(chol, np.eye(len(slopes)))
    values, basis = np.linalg.eigh(inverse @ helical @ inverse.conj().T)
    # Independently integrate the two extremizers in the original time domain.
    nodes, weights = np.polynomial.legendre.leggauss(96)
    times = seconds * (1 + nodes) / 2
    waves = np.exp(times[:, None] * slopes)
    for value, column in zip(values, basis.T):
        amplitudes = np.linalg.solve(chol.conj().T, column)
        strain = waves @ amplitudes
        news = waves @ (slopes * amplitudes)
        energy_norm = np.dot(weights, abs(news)**2)
        signed_flux = energy_norm + helical_rate * np.dot(weights, np.imag(strain.conj() * news))
        np.testing.assert_allclose(signed_flux / energy_norm, value, rtol=2e-9, atol=2e-9)
    assert helical[0, 0].real > 0 and helical[1, 1].real > 0
    threshold = math.sqrt(helical[0, 0].real * helical[1, 1].real) / abs(helical[0, 1])
    if threshold < 1:
        for overlap, expected_negative in ((threshold / 2, False), ((1 + threshold) / 2, True)):
            angular = np.array([[1, overlap], [overlap, 1]])
            assert bool(np.linalg.eigvalsh(helical * angular)[0] < 0) == expected_negative
    return {"common_angular_profile_range": [float(x) for x in values],
            "angular_overlap_must_exceed_for_negative_flux": float(threshold)}


def compute(data):
    masses = data["detector_remnant_mass_solar_nominal_low_high"]
    spins = data["spin_nominal_low_high"]
    scale = data["solar_mass_time_s"]
    m = data["m"]
    def rate(mass, spin):
        return m * spin / (2 * mass * scale * (1 + math.sqrt(1 - spin**2)))
    central = rate(masses[0], spins[0])
    boxes = {}
    slopes = []
    for mode in ("fundamental", "overtone"):
        freqs = data[f"{mode}_frequency_Hz_nominal_low_high"]
        decay = data[f"{mode}_damping_per_s_nominal_low_high"]
        assert 2 * math.pi * min(freqs) > max(decay)
        limits = [fractional_flux(f, g, rate(mass, spin)) for f, g, mass, spin in
                  itertools.product(freqs[1:], decay[1:], masses[1:], spins[1:])]
        boxes[mode] = {"central": fractional_flux(freqs[0], decay[0], central),
                       "cartesian_range": [min(limits), max(limits)]}
        slopes.append(complex(-decay[0], -2 * math.pi * freqs[0]))
    windows = {str(ms): extremal_flux(np.array(slopes), central, ms / 1000)
               for ms in data["windows_ms"]}
    assert (windows["0.5"]["common_angular_profile_range"][0] < 0
            < windows["20"]["common_angular_profile_range"][0])
    return {"detector_frame_horizon_mOmega_over_2pi_Hz": central / (2 * math.pi),
            "single_mode_outgoing_fractions": boxes,
            "two_mode_all_amplitude_bounds_by_ms_nominal": windows}


def canonical(item):
    if isinstance(item, dict):
        return {key: canonical(val) for key, val in item.items()}
    if isinstance(item, list):
        return [canonical(val) for val in item]
    return float(format(item, ".10g"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    replay = cli.parse_args().check
    result = canonical(compute(json.loads((HERE / "inputs.json").read_bytes())))
    encoded = (json.dumps(result, indent=2) + "\n").encode()
    dest = HERE / "results.json"
    if replay:
        if json.loads(dest.read_bytes()) != result:
            raise SystemExit("Different numerical flux bounds.")
    else:
        dest.write_bytes(encoded)
    print(hashlib.sha256(encoded).hexdigest()[:12])
