"""Static dilation kernel and a closed, two-site source's acoustic emission."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


OUT = Path(__file__).with_name("independent_results.json")


def lattice_response(length, z):
    kt, kl = 1., 3.
    table = np.zeros((length,) * 3, dtype=complex)
    for index in np.ndindex(table.shape):
        d = np.expm1(2j * np.pi * np.array(index) / length)
        norm = np.vdot(d, d).real
        if norm == 0:
            continue
        dynamical = kt * norm * np.eye(3) + (kl - kt) * np.outer(d, d.conj())
        result = np.vdot(d, np.linalg.solve(dynamical - z*z*np.eye(3), d))
        assert abs(result - norm / (kl * norm - z*z)) < 1e-11
        table[index] = result
    return np.fft.ifftn(table)


def geometry(x):
    return 2 * (1 - math.sin(x) / x)


def spectral(x):
    return x**3 * geometry(x)


def run():
    length = 7
    static = lattice_response(length, 0.)
    expectation = np.full(static.shape, -1/(3*length**3))
    expectation[0, 0, 0] += 1/3
    assert np.max(np.abs(static - expectation)) < 1e-12
    # Two-site source with opposite transition matrix elements, at 0 and x=1.
    z = 0.6 + 0.02j
    kernel = lattice_response(length, z)
    transfer = kernel - np.roll(kernel, 1, axis=0)
    mirror, witness = transfer[4, 2, 0], transfer[0, 2, 0]
    assert abs(mirror) < 1e-12 and abs(witness) > 1e-4
    # Independently integrate the solid-angle weight of a pair of sources.
    mu, weights = np.polynomial.legendre.leggauss(28)
    for x in (0.1, 0.2, 0.4, 1.0, 2.0):
        by_angle = float(np.dot(weights, abs(1 - np.exp(1j*x*mu))**2) / 2)
        assert abs(by_angle - geometry(x)) < 3e-14
    transitions = {str(x): round(spectral(2*x) / spectral(x), 8)
                   for x in (0.1, 0.2, 0.5, 1.0)}
    # hbar in eV s; reference fitted d from Hofmann et al., not an independent d.
    hbar = 6.582119569e-16
    sound_speed = 5000.
    crossover = [round(1e6*hbar*sound_speed/(d_nm*1e-9), 6)
                 for d_nm in (271, 251)]
    return {
        "finite_periodic_grid_L7_KT1_KL3_rho1": {
            "static_nonlocal_uniform_kernel": round(float(expectation[0, 2, 0]), 10),
            "resolved_frequency_real_imag": [z.real, z.imag],
            "mirror_site_4_2_0_abs": round(float(abs(mirror)), 12),
            "other_site_0_2_0_real_imag": [round(float(witness.real), 10),
                                            round(float(witness.imag), 10)]},
        "normalized_two_site_transition_spectral_power_doubling_vs_omega_d_over_c":
            transitions,
        "single_site_doubling": 8,
        "closed_pair_infrared_doubling": 32,
        "published_GaAs_fitted_distance_nm": [251, 271],
        "GaAs_omega_d_over_c_eq_one_energy_microeV": crossover,
        "published_GaAs_removed_low_detuning_microeV": 10,
        "quoted_PE_over_DP_strength_scale_at_100microeV": round(1.6e8/7.3e6, 4),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = run()
    if args.check:
        if report != json.loads(OUT.read_text(encoding="utf-8")):
            raise SystemExit("3104 independent output mismatch")
        print("3104 independent checks passed")
    else:
        OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
