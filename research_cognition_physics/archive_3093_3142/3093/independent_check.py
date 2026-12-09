"""Closed-ring two-form exchange vs orientation-even probes; independent of main."""
import argparse
import json
from pathlib import Path

import numpy as np


def circular_kernel(distance, count=8192):
    # Radius is the unit of length. Returns K/a and -dK/dz.
    theta = 2*np.pi*np.arange(count)/count
    cosine = np.cos(theta)
    squared = distance**2 + 2*(1-cosine)
    return np.pi*np.mean(cosine / np.sqrt(squared)), np.pi*np.mean(distance*cosine/squared**1.5)


def two_curve_check(distance, reverse=False, count=240):
    # Direct double integral in three dimensions with polygon segment midpoints.
    theta = 2*np.pi*np.arange(count)/count
    points = np.stack([np.cos(theta), np.sin(theta), np.zeros(count)], axis=1)
    top = (points[::-1] if reverse else points) + [0., 0., distance]
    def chords(polygon):
        segments = np.roll(polygon, -1, axis=0) - polygon
        assert np.linalg.norm(segments.sum(axis=0)) < 1e-12
        return polygon + 0.5*segments, segments
    bottom, dx = chords(points)
    top, dy = chords(top)
    r = np.linalg.norm(bottom[:, None, :] - top[None, :, :], axis=2)
    dot = dx @ dy.T
    return np.sum(dot/r)/(4*np.pi), np.sum(dot*distance/r**3)/(4*np.pi)


def result():
    def clean(x):
        return float(format(float(x), ".11g"))
    radii = [1., 2., 4., 20.]
    table = []
    first_energy, first_force = circular_kernel(1.)
    for separation in radii:
        energy, force = circular_kernel(separation)
        alternative = two_curve_check(separation)
        reverse = two_curve_check(separation, reverse=True)
        assert np.allclose(alternative, -np.array(reverse), rtol=1e-11)
        assert np.allclose(alternative, [energy, force], rtol=4e-4)
        h = 1e-4 * separation
        derivative = (circular_kernel(separation-h)[0] - circular_kernel(separation+h)[0])/(2*h)
        assert np.isclose(derivative, force, rtol=1e-6)
        table.append({"z_over_a": separation, "K_over_a": clean(energy),
                      "minus_K_prime": clean(force),
                      "ratio_energy_to_z_a": clean(energy/first_energy),
                      "ratio_force_to_z_a": clean(force/first_force)})
    kfar, ffar = circular_kernel(150)
    assert np.isclose(kfar*150**3, np.pi/2, rtol=3e-4)
    assert np.isclose(ffar*150**4, 3*np.pi/2, rtol=4e-4)

    # Use a maximally entangled four-label reference and apply just the spin-2 filter.
    bell = np.eye(4)/2
    projector = np.diag([1, 0, 0, 1])
    selected = projector @ bell
    probability = np.vdot(selected, selected).real
    old_ref = bell.T @ bell
    new_ref = selected.T @ selected / probability
    return {"round": 3093, "kernel": table, "geometric_radius_unit": 1,
            "helium_example_rho_kg_m3": 145, "helium_example_kappa_m2_s": 1e-7,
            "helium_example_R_m": 1e-6,
            "magnitude_helium_force_z_equals_a_N": clean(145*1e-14*first_force),
            "magnitude_helium_odd_force_difference_z_equals_a_N": clean(2*145*1e-14*first_force),
            "spin2_postselect_probability_for_max_entangled": clean(probability),
            "postselected_reference_trace_distance": clean(0.5*sum(np.linalg.svd(new_ref-old_ref, compute_uv=False)))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    values = result()
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == values
        print("3093 closed-loop orientation and partner test passed")
    else:
        path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")

