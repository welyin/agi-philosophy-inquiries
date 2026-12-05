"""Isothermal softening and the maximum heat-to-area conversion of three fixed gaps."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

ones = np.ones(3)
transfer01 = np.array([-1., 1., 0.])
transfer21 = np.array([0., 1., -1.])
bypass = np.array([-1., 0., 1.])
words = np.array(list(itertools.product((0, 1), repeat=3)))
temperature = 1 / np.log(2.)
beta = 1 / temperature
p = 1 / 3
variance_factor = beta * p * (1 - p)


def equilibrium(area, temp, slopes, stiffness):
    # A denotes a measured increment from the same reference face.
    levels = words @ (ones + area * slopes)
    weights = np.exp(-levels / temp)
    probs = weights / weights.sum()
    occupations = probs @ words
    baseline = p * np.sum(slopes)
    force = stiffness * area + occupations @ slopes - baseline
    entropy = -np.dot(probs, np.log(probs))
    return force, entropy


def clean(x):
    return round(float(x), 10) + 0.


def test_frame(slopes, stiffness):
    relaxed = stiffness - variance_factor * np.dot(slopes, slopes)
    assert relaxed > 0
    step = 1.e-5
    plus = equilibrium(step, temperature, slopes, stiffness)
    minus = equilibrium(-step, temperature, slopes, stiffness)
    measured_relaxed = (plus[0] - minus[0]) / (2 * step)
    measured_entropy_slope = (plus[1] - minus[1]) / (2 * step)
    warm = equilibrium(0., temperature+step, slopes, stiffness)[0]
    cold = equilibrium(0., temperature-step, slopes, stiffness)[0]
    assert np.isclose(relaxed, measured_relaxed, atol=1.e-8)
    assert np.isclose(measured_entropy_slope, -(warm-cold)/(2*step), atol=1.e-8)
    transfers = []
    for name, direction in [("0_to_1",transfer01),("2_to_1",transfer21),("0_to_2",bypass)]:
        displacement = -np.dot(slopes, direction)/stiffness
        inferred = temperature*measured_entropy_slope*displacement
        analyt = variance_factor*np.sum(slopes)*np.dot(slopes,direction)/stiffness
        assert abs(analyt-inferred)<1.e-8
        transfers.append(dict(direction=name, actual_energy_into_1_per_transfer=clean(direction[1]),
                              area_entropy_energy_per_transfer=clean(analyt)))
    return dict(slopes=slopes.round(10).tolist(), frozen_stiffness=clean(stiffness),
                equilibrated_stiffness=clean(relaxed), thermal_softening_fraction=clean(1-relaxed/stiffness),
                equilibrium_entropy_slope=clean(measured_entropy_slope), transfers=transfers)


def compute():
    hot = ones / np.sqrt(3)
    route = transfer01 / np.sqrt(2)
    two_paths = np.array([-1., 2., -1.])/np.sqrt(6)
    frames = []
    for axis in (route, two_paths):
        # Negative slopes give a positive equilibrium entropy derivative.
        g = -(hot + axis)
        match = variance_factor * np.sum(g) * np.dot(g, transfer01)
        frames.append(test_frame(g, match))
    general, scalable = frames
    assert np.isclose(general["thermal_softening_fraction"],2/np.sqrt(6))
    assert np.isclose(scalable["thermal_softening_fraction"],2*np.sqrt(2)/3)
    assert np.allclose([a["area_entropy_energy_per_transfer"] for a in general["transfers"]],
                       [1.,.5,.5])
    assert np.allclose([a["area_entropy_energy_per_transfer"] for a in scalable["transfers"]],
                       [1.,1.,0.])
    coeff = (np.outer(ones,transfer01)+np.outer(transfer01,ones))/2
    restricted = np.column_stack([hot,two_paths])
    assert np.isclose(np.linalg.norm(coeff,2),np.sqrt(6)/2)
    assert np.isclose(np.linalg.norm(restricted.T@coeff@restricted,2),3/(2*np.sqrt(2)))
    # Frozen, equilibrated pointer with a calibrated zero before readout.
    # Independent frames contain M identical triplets; only one is pulsed.
    test_g = np.array([1.,7.,1.])
    k0 = 12*np.log(2)
    assert np.isclose(test_frame(test_g,k0)["equilibrated_stiffness"]/k0,1/18)
    normal = NormalDist()
    thermal_pointer = []
    for copies in (1,32,128,512):
        displacement = 6/(copies*k0)
        variance = temperature/(copies*k0)
        snr = displacement / np.sqrt(variance)
        assert np.isclose(snr**2,3/copies)
        trials = int(np.ceil(normal.inv_cdf(.99)**2/snr**2))
        thermal_pointer.append(dict(copies=copies, rms_area=clean(np.sqrt(variance)),
                                    area_shift_for_one_gap=clean(displacement),
                                    equal_prior_error_per_one_gap_sign=clean(normal.cdf(-snr)),
                                    known_unit_sign_trials_for_one_percent_error=trials,
                                    noise_variance_in_inferred_gap_units=clean(variance/displacement**2)))
    return dict(round=2443, units="gap and Boltzmann constant set to one; fixed physical area unit",
                one_route_minimum_fraction=clean(2/np.sqrt(6)),
                all_balanced_routes_minimum_fraction=clean(2*np.sqrt(2)/3),
                frames=frames, thermal_pointer=thermal_pointer,
                max_single_route_gain_if_softening_at_most_10_percent=clean(np.sqrt(6)/20))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(compute(),ensure_ascii=False,indent=2)+"\n").encode()
    destination=Path(__file__).with_name("independent_results.json")
    if args.check or destination.exists():
        assert destination.read_bytes()==raw
    else:
        with destination.open("xb") as out:
            out.write(raw)
    print("2443 independent",hashlib.sha256(raw).hexdigest()[:12])

