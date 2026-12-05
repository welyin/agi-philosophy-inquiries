"""Port tomography and finite-aperture dark counts for the two Maxwell histories."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def prob_click(mu):
    return -math.expm1(-mu)


def number(value):
    return round(float(value), 10) + 0.


def square_root(matrix):
    eigen, vectors = np.linalg.eigh(matrix)
    assert min(eigen) >= -1e-12
    return (vectors * np.sqrt(np.maximum(eigen, 0.))) @ vectors.conj().T


def tomography(a, b):
    p, q = np.vdot(a, a).real, np.vdot(b, b).real
    mixed = np.linalg.norm((a + b) / np.sqrt(2))**2
    quadrature = np.linalg.norm((a + 1j * b) / np.sqrt(2))**2
    h = mixed - (p + q) / 2 + 1j * ((p + q) / 2 - quadrature)
    assert np.isclose(h, np.vdot(a, b))
    projection = b - a * h / p
    assert np.isclose(np.vdot(projection, a), 0)
    return float(p), float(q), h, float(np.vdot(projection, projection).real)


def bin_mass(n, k, p):
    return math.comb(n, k) * p**k * (1 - p)**(n - k)


def evaluate():
    old = json.loads((HERE.parent / "../archive_2416_2450/2449" / "results.json").read_text(encoding="utf8"))
    r = old["partially_reflecting"][0]["inferred_R_A_T"][0]
    throughput = r**3
    assert np.isclose(throughput, old["partially_reflecting"][0]["terminal_energy"])
    bound = (2 * throughput - 1) / throughput
    # Per-step attenuation on the antisymmetric channel. Each step is passive
    # and the cumulative powers on BOTH specified basis vectors are r**k.
    ratios, previous = [], 1.
    for k in range(1, 4):
        eig_low = 2 * r**k - 1
        ratios.append(eig_low / previous)
        previous = eig_low
    hphase = np.exp(0.73j)
    gram = np.array([[throughput, (1-throughput) * hphase],
                     [(1-throughput) * hphase.conjugate(), throughput]])
    retained = square_root(gram)
    losses = square_root(np.eye(2) - gram)
    full = np.vstack((retained, losses))
    assert np.allclose(full.conj().T @ full, np.eye(2))
    _, _, _, worst = tomography(retained[:, 0], retained[:, 1])
    assert np.isclose(worst, bound)
    # Two equal ports, the second applies a pi/3 relative phase per bounce.
    d_plus = np.array([1., 1.]) / np.sqrt(2)
    d_minus = np.array([1., -1.]) / np.sqrt(2)
    retarder = np.diag([1., np.exp(1j * np.pi / 3)])
    jones_three = np.linalg.matrix_power(retarder, 3)
    route = math.sqrt(throughput / 2) * np.vstack((np.eye(2), jones_three))
    a, b = route @ d_plus, route @ d_minus
    _, _, _, resolved = tomography(a, b)
    a_cells, b_cells = a.reshape(2, 2), b.reshape(2, 2)
    for cells in (a_cells, b_cells):
        marginal = sum(np.outer(x, x.conj()) for x in cells)
        assert np.allclose(marginal, np.eye(2) * throughput / 2)
    assert np.linalg.matrix_rank(a_cells) == 2
    local = sum(tomography(x, y)[3] for x, y in zip(a_cells, b_cells))
    assert np.isclose(local, resolved) and np.isclose(resolved, throughput)
    # A separate router encodes the two histories in a coherent relative path
    # sign. Independent dark tests within each port are then both blind.
    x = np.array([[1., 0.], [1., 0.]]) * math.sqrt(throughput / 2)
    y = x * np.array([[1.], [-1.]])
    _, _, _, path_combined = tomography(x.ravel(), y.ravel())
    path_separate = sum(tomography(i, j)[3] for i, j in zip(x, y))
    assert np.isclose(path_separate, 0) and np.isclose(path_combined, throughput)
    dmax, efficiency, n, cutoff = .01, .8, 32, 3
    lower_independent = prob_click(efficiency * bound) / 2
    false_positive = sum(bin_mass(n, k, dmax) for k in range(cutoff, n + 1))
    missed = sum(bin_mass(n, k, lower_independent) for k in range(cutoff))
    assert max(false_positive, missed) < .05
    # Reflection is identical on both axes. Only the actual destinations of
    # the other tenth of the beam differ.
    absorptance = np.array([.08, 0.])
    forward = 1 - r - absorptance
    weights = np.array([[1., 0.], [.5, .5]])
    factor = sum(r**k for k in range(3))
    absorbed = factor * weights @ absorptance
    transmitted = factor * weights @ forward
    assert np.allclose(absorbed + transmitted + throughput, 1)
    first_kick = .8 * weights @ (2 * r + absorptance)
    assert np.isclose(first_kick[0] - first_kick[1], .032)
    return {"round": 2451, "old_per_encounter_R": r, "terminal_p_equals_q": number(throughput),
            "largest_overlap_amplitude": number(1-throughput),
            "Al6061_45deg_fitted_normalized_polarization_percent": number(.35 * math.sin(math.pi/4) * math.tan(math.pi/4)),
            "allowed_min_max_dark_mean_photon_number_on_opposite_history": [number(bound), number(throughput)],
            "allowed_min_max_independent_all_prepared_dark_click_rate": [
                number(prob_click(bound) / 2), number(prob_click(throughput) / 2)],
            "extremizing_chain_transmissions_on_weaker_eigenchannel": [number(v) for v in ratios],
            "two_angle_example": {"common_polarization_single_dark_analyzer": 0.,
                                  "angle_resolved_dark_mean": number(local), "coherent_dark_mean": number(resolved)},
            "path_phase_example": {"angle_resolved_dark_mean": number(path_separate),
                                   "recombined_dark_mean": number(path_combined)},
            "same_reflected_power_distinct_material": {
                "absorbed_three_hits_common_and_independent": list(map(number, absorbed)),
                "straight_through_three_hits_common_and_independent": list(map(number, transmitted)),
                "first_hit_normal_impulse_in_E0_per_c": list(map(number, first_kick)),
                "three_normal_impulse_differences_in_E0_per_c": [number(.032 * r**k) for k in range(3)]},
            "calibrated_threshold": {"n_all_prepared": n, "positive_if_at_least": cutoff,
                                     "maximum_common_click_probability": dmax,
                                     "minimum_opposite_mode_efficiency": efficiency,
                                     "minimum_independent_click_probability": number(lower_independent),
                                     "maximum_false_positive": number(false_positive),
                                     "maximum_missed_independent_wiring": number(missed)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = HERE / "independent_results.json"
    data = (json.dumps(evaluate(), ensure_ascii=False, indent=2) + "\n").encode("utf8")
    if args.check or target.exists():
        assert target.read_bytes() == data
    else:
        target.write_bytes(data)
    print("2451 independent", hashlib.sha256(data).hexdigest()[:12])
