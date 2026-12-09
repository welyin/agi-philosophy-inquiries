"""Finite compact harmonic ring. Cross-check normal modes and local slip overlaps."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rounded(x):
    return round(float(x), 10)


def ring(sites, kinetic, spring, twist, slip):
    length = sites
    speed = math.sqrt(kinetic * spring)
    phase_gap = kinetic / (2 * length)
    winding_gap = 2 * math.pi**2 * spring / length
    steps = np.arange(length)
    gradient = np.roll(np.eye(length), -1, axis=0) - np.eye(length)
    lap = gradient.T @ gradient
    squared, vectors = np.linalg.eigh(lap)
    q = 2 * np.sin(math.pi * steps[1:] / length)
    np.testing.assert_allclose(np.sort(q**2), squared[1:], atol=1e-12)
    inverse_width = (vectors[:, 1:] * np.sqrt(squared[1:] * spring / kinetic)) @ vectors[:, 1:].T
    across = np.eye(length)[:, 0]
    displacement = np.linalg.lstsq(gradient, -2 * math.pi * (across - 1 / length), rcond=None)[0]
    np.testing.assert_allclose(gradient @ displacement, -2 * math.pi * (across - 1 / length), atol=1e-12)
    overlap = math.exp(-float(displacement @ inverse_width @ displacement) / 4)
    series = math.exp(-math.pi**2 * math.sqrt(spring / kinetic) * np.sum(1 / q) / length)
    np.testing.assert_allclose(overlap, series, atol=1e-12)
    for winding in (-1, 0, 1, 2):
        residual = gradient @ (winding * displacement) + 2 * math.pi * winding * across - twist / length
        np.testing.assert_allclose(spring * (residual @ residual) / 2,
                                   winding_gap * (winding - twist / (2 * math.pi))**2)
        lifted = np.r_[2 * math.pi * winding * steps / length, 2 * math.pi * winding]
        np.testing.assert_allclose(np.mean(lifted[1:] - lifted[:-1]), 2 * math.pi * winding / length)

    def projector(spin):
        return abs(np.mean(np.exp(2j * math.pi * steps * spin / length)))**2

    half = (length - 1) // 2
    alias_energy = speed * (2 * q[half-1] + q[0])
    assert alias_energy >= 4 * speed
    # The slope bound for each distinct oscillator and the zero modes implies the
    # bound for arbitrary Fock occupations by the triangle inequality.
    assert all(speed * q[r-1] + 1e-12 >= 4 * speed * r / length for r in range(1, half + 1))
    for m in range(-4, 5):
        for w in range(-4, 5):
            assert phase_gap*m*m + winding_gap*w*w + 1e-12 >= 4*speed*abs(m*w)/length
    recovered_speed = length * math.sqrt(phase_gap * winding_gap) / math.pi
    np.testing.assert_allclose(recovered_speed, speed)
    assert projector(0) > 1 - 1e-10 and projector(1) < 1e-20 and projector(length) > 1 - 1e-10
    phase_sum = np.sum(np.exp(2j * math.pi * steps / length))
    assert abs(phase_sum) < 1e-10
    return {
        "sites": length,
        "momentum_and_winding_gaps": [rounded(phase_gap), rounded(winding_gap)],
        "radius_over_sqrt_alpha_from_gaps": rounded((winding_gap / phase_gap)**0.25),
        "speed_from_gaps": rounded(recovered_speed),
        "left_current_candidate_and_first_phonon": [rounded(phase_gap+winding_gap), rounded(speed*q[0])],
        "relative_current_splitting": rounded((phase_gap + winding_gap)/(speed*q[0])-1),
        "unprojected_one_one_with_opposite_first_oscillator_energy": rounded(phase_gap+winding_gap+speed*q[0]),
        "cyclic_success_for_D_0_1_L": [rounded(projector(x)) for x in (0, 1, length)],
        "first_constructed_alias_energy_in_v": rounded(alias_energy / speed),
        "local_slip_overlap": rounded(overlap),
        "uniform_first_order_gap_m0": rounded(2 * slip * length * overlap),
        "uniform_first_order_gap_m1": rounded(2 * slip * overlap * abs(phase_sum)),
        "single_link_first_order_gap": rounded(2 * slip * overlap),
        "perturbation_norm_upper_bound": rounded(2 * slip * length)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    settings = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    results = [ring(length, math.pi * settings["capital_U_over_pi"],
                    settings["capital_K_times_pi"] / math.pi,
                    math.pi * settings["twist_for_slip_in_pi"], settings["weak_slip_strength"])
               for length in settings["sites"]]
    if args.check:
        assert json.loads((HERE / "results.json").read_text(encoding="utf-8")) == results
        print("3146 compact ring and slip checks passed")
    else:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
