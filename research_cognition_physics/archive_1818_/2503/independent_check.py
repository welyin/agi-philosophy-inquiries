"""Resolve the two-forward-packet energy exposure by physical whole-packet swap."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def factor_swap(which):
    basis = [(a,i,b,j) for a in range(3) for i in range(2)
             for b in range(3) for j in range(2)]
    lookup = {state: idx for idx, state in enumerate(basis)}
    result = np.zeros((36, 36))
    for idx, (a,i,b,j) in enumerate(basis):
        other = (b,i,a,j) if which == "three" else (a,j,b,i)
        result[lookup[other], idx] = 1
    return result


def replay_probability(proj, energies, time):
    eigen, vectors = np.linalg.eigh(energies)
    pulse = (vectors * np.exp(-1j * time * eigen)) @ vectors.T
    amplitude = np.trace(proj @ pulse) / np.trace(proj)
    return float(abs(amplitude)**2)


def evaluate():
    identity = np.eye(36)
    color = factor_swap("three")
    weak = factor_swap("two")
    assert np.array_equal(color @ weak, weak @ color)
    total = color @ weak
    even, odd = (identity+total)/2, (identity-total)/2
    casimir_c = 7*identity/3 + color
    casimir_w = identity + weak
    kc, kw = 0.6, 0.2
    electric = kc * casimir_c + kw * casimir_w
    mixed_sector = (identity-color) @ (identity+weak)/4
    sectors = {}
    for col in (1, -1):
        for wea in (1, -1):
            sector = (identity + col*color) @ (identity + wea*weak)/4
            dim = int(np.trace(sector))
            assert np.allclose(sector @ sector, sector)
            sectors[f"{col},{wea}"] = [dim, round(float(np.trace(electric @ sector)/dim), 8)]
    e1 = 4*kc/3 + 3*kw/4
    dplus = sectors["1,1"][1] - sectors["-1,-1"][1]
    dminus_from_calibration = (48*e1-25*dplus)/7
    actual_minus = sectors["1,-1"][1] - sectors["-1,1"][1]
    assert math.isclose(actual_minus, dminus_from_calibration, abs_tol=1e-12)
    t = math.pi/dplus
    even_prob = replay_probability(even, electric, t)
    odd_prob = replay_probability(odd, electric, t)
    np.testing.assert_allclose([even_prob, odd_prob], [25/49, 13/25], atol=1e-12)
    nonadditive = electric + actual_minus * mixed_sector
    # The extra projector acts on neither a single packet nor the even sectors.
    assert np.allclose(even @ nonadditive, even @ electric)
    odd_nonadditive = replay_probability(odd, nonadditive, t)
    np.testing.assert_allclose(odd_nonadditive, 1, atol=1e-12)
    # Arbitrary invariant SU(6) spectral weights on its two crossed sectors.
    competitor = 2.39*even + 1.79*odd
    for proj in [even, odd]:
        np.testing.assert_allclose(replay_probability(proj, competitor, t), 1)
    return {"round": 2503, "forward_sectors_order_color_then_weak_swap": sectors,
            "conditional_start_fractions_even_odd": [21/36,15/36],
            "one_packet_gap":e1, "same_edge_even_energy_split":dplus,
            "signed_odd_energy_split_predicted_from_two_calibrations":dminus_from_calibration,
            "test_time_hbar_one":t, "whole_purification_return_even":even_prob,
            "whole_purification_return_odd":odd_prob, "odd_return_in_gauge_invariant_surcharge_comparator":odd_nonadditive,
            "link_dimensions_vacuum_single_and_two_forward": {
                "product":1+6**2+sum(val[0]**2 for val in sectors.values()),
                "single_SU6": 1+6**2+21**2+15**2}}


def stable(v):
    if isinstance(v, dict):
        return {k:stable(t) for k,t in v.items()}
    if isinstance(v, list):
        return [stable(t) for t in v]
    return round(v, 10) if isinstance(v, float) else v


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    verify = ap.parse_args().check
    contents = (json.dumps(stable(evaluate()), indent=2)+"\n").encode()
    target = Path(__file__).with_name("independent_results.json")
    if verify:
        assert target.read_bytes() == contents
    else:
        target.write_bytes(contents)
    print("2503 independent", hashlib.sha256(contents).hexdigest()[:12])
