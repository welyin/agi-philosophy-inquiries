"""Two calibrated optical modes, no count postselection. All gains below are test designs."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def uv_isometry(g, n, m, k, ell):
    """Trace the positive-frequency output of the two-mode creation isometry."""
    if n + k != m + ell:
        return 0.0

    def amplitude(seed, out):
        return (math.sqrt(math.comb(seed + out, out))
                * (g / (1 + g)) ** (out / 2) / (1 + g) ** ((seed + 1) / 2))

    return amplitude(n, k) * amplitude(m, ell)


def uv_heterodyne(g, n, m, k, ell):
    """Angular integral and exact radial Gaussian moment of coherent-state POVM."""
    if n + k != m + ell:
        return 0.0
    norm = math.sqrt(math.prod(math.factorial(j) for j in (n, m, k, ell)))
    return math.factorial(n + k) * g ** ((k + ell) / 2) / (norm * (1 + g) ** (n + k + 1))


def recombined(g, eta, n_old, phase):
    """An independent expansion of both detected modes against all four inputs."""
    c, s = math.sqrt(1 + g), math.sqrt(g)
    e = complex(math.cos(phase), math.sin(phase))
    # Inputs are the old seed, unused idler, and independent two loss ports.
    old_coeff = math.sqrt(eta) * (c * c - e * s * s)
    idler_creation = math.sqrt(eta) * c * s * (1 - e)
    loss_annihilation = math.sqrt(1 - eta) * c
    loss_creation = -math.sqrt(1 - eta) * s * e
    assert abs(abs(old_coeff)**2 - abs(idler_creation)**2
               + loss_annihilation**2 - abs(loss_creation)**2 - 1) < 1e-12
    occupation = abs(old_coeff)**2 * n_old + abs(idler_creation)**2 + abs(loss_creation)**2
    anomalous_sq = abs(old_coeff)**2 * n_old * (n_old + 1)
    return occupation, anomalous_sq - n_old * occupation


def run():
    max_error = 0.0
    entries = 0
    for gain in (0.037, 0.25, 0.7, 2.0):
        for n in range(5):
            for m in range(5):
                for k in range(15):
                    for ell in range(15):
                        max_error = max(max_error, abs(uv_isometry(gain, n, m, k, ell)
                                                       - uv_heterodyne(gain, n, m, k, ell)))
                        entries += 1
    assert max_error < 1e-13

    g, eta, n_old = 0.25, 0.5, 1.0
    eta_cut = g / (1 + g)
    margin = n_old * (eta - (1 - eta) * g)
    for e in (eta_cut, eta, 0.11, 0.88, 1.0):
        for phi in (0.0, 0.4, math.pi / 2, math.pi):
            empty, _ = recombined(g, e, 0.0, phi)
            expect = (1 - e) * g + 4 * e * g * (1 + g) * math.sin(phi / 2)**2
            assert abs(empty - expect) < 1e-13
            assert abs(recombined(g, e, n_old, phi)[1] - n_old * (e - (1 - e)*g)) < 1e-13

    pair_n = eta * g
    pair_m = eta * math.sqrt(g * (1 + g))
    low = recombined(g, eta, 0., 0.)[0]
    high = recombined(g, eta, 0., math.pi)[0]
    flat = (1 + g) * pair_n + g * (pair_n + 1)
    assert abs(flat - (low + high) / 2) < 1e-12
    return {
        "round": 2584,
        "interpretation": "synthetic single-pair predictions, no measured gain, transmission or entanglement",
        "matrix_elements_compared": entries,
        "fock_absolute_tolerance": 1e-13,
        "example": {
            "pair_creation_gain_g": g, "balanced_power_efficiency_eta": eta,
            "mean_in_seed_each_of_purification": n_old,
            "unseeded_pair_witness_margin": round(pair_m**2 - pair_n**2, 10),
            "symmetric_independent_added_occupancy_threshold_each": round(pair_m - pair_n, 10),
            "unseeded_decoded_mode_phase_0_pi_mean_occupations": [round(low, 10), round(high, 10)],
            "number_dephased_alternative_mean_occupation_all_phases": round(flat, 10),
            "old_reference_witness_margin": round(margin, 10),
            "inverse_mode_witness_efficiency_threshold": eta_cut,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    data = (json.dumps(run(), indent=2) + "\n").encode()
    out = Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        if out.read_bytes() != data:
            raise SystemExit("independent 2584 mismatch")
    else:
        out.write_bytes(data)
    print("2584 independent", hashlib.sha256(data).hexdigest()[:12])
