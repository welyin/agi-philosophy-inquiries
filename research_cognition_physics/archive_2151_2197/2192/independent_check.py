"""Positive heat relocation profiles; axial size and independent angular holdout."""
from argparse import ArgumentParser
import json
from math import sqrt
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


def clock_kernel(r, s):
    # Stable even for small radius s.
    d = np.hypot(r, s)
    return s*s/(r*d*(r+d))


def relative(r1, r2, s):
    if s == 0:
        return (r1/r2)**3
    return float(clock_kernel(r2, s)/clock_kernel(r1, s))


def directional_kernel(clock, axis):
    r = np.linalg.norm(clock)
    inv = 0.5*(1/np.linalg.norm(clock-axis) + 1/np.linalg.norm(clock+axis))
    return 1/r-inv


def calculate():
    b = .5
    outer, middle = relative(1, 2, 1), relative(1, 2, b)
    radii = np.array([b, 1.])
    weights = np.array([.2, .8])
    first = clock_kernel(1, radii)
    measured = float(weights @ clock_kernel(2, radii)/(weights @ first))
    light_fraction = (outer-measured)/(outer-middle)
    assert abs(light_fraction - weights[0]*first[0]/(weights@first)) < 1e-12
    energy_fraction = (first[1]-weights@first)/(first[1]-first[0])
    assert abs(energy_fraction-weights[0]) < 1e-12
    samples = np.linspace(0., 1., 257)
    assert np.all(np.diff([relative(1,2,s) for s in samples]) > 0)
    ax, ay, az = np.eye(3)
    for r in (.25, .75, 1., 2., 5.):
        assert abs(directional_kernel(r*az, ax)-directional_kernel(r*az, ay)) < 1e-12
    # A single separately located reference is neutral for both angular fixtures.
    shared_clock = np.array([27., 27., sqrt(206)])/26
    for axis in (ax, ay):
        assert abs(directional_kernel(shared_clock, axis)) < 1e-13
    remote_clock = 10
    m_ref = float(weights @ clock_kernel(remote_clock, radii))
    measured_near = float(weights @ first)-m_ref
    measured_far = float(weights @ clock_kernel(2,radii))-m_ref
    correction = float(clock_kernel(remote_clock, 1))
    inferred = [measured_far/measured_near,
                (measured_far+correction)/(measured_near+correction)]
    assert inferred[0] <= measured <= inferred[1]
    transverse = [directional_kernel(2*ax, axis) for axis in (ax, ay)]
    assert np.allclose(transverse, [-1/6, .5-1/sqrt(5)])
    return {"support_in_plane_perpendicular_to_clocks_radius_limit": 1,
            "axis_far_to_near_sharp_interval": [0.125, round(outer, 10)],
            "radius_one_half_ratio": round(middle, 10),
            "twenty_percent_at_half_radius": {
                "actual_clock_ratio":round(measured, 10),
                "upper_fraction_of_near_signal_in_inner_disc":round(light_fraction,10),
                "upper_fraction_of_total_heat_with_absolute_calibration":round(float(energy_fraction),10)},
            "matched_axial_clocks_transverse_signed_holdout": np.round(transverse,10).tolist(),
            "finite_reference_neutral_for_both_orientations":np.round(shared_clock,9).tolist(),
            "spread_fixture_ratio_interval_with_third_clock_at_10":np.round(inferred,9).tolist(),
            "transverse_separation_in_kernel_units":round(float(transverse[1]-transverse[0]),10)}


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        assert result == json.loads((HERE/"independent_results.json").read_bytes())
        print("2192 verified sharp radial bounds, deposited energy fraction and signed transverse holdout")
    else:
        print(json.dumps(result, indent=2))
