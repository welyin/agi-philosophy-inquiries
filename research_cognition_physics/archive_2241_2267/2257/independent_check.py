"""Distinguish transported rest mass from stored energy on the same pair of carriers."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path


C = 299792458
G = F(667430, 10**16)
HEIGHT = 300  # Illustrative head of the same order as the published site description.
Q = 10**6  # J, proposed independent energy payload; never a reservoir measurement.


def controls(slot):
    low_pair = slot % 4
    high_pair = slot // 4
    return (-1)**low_pair.bit_count(), (-1)**high_pair.bit_count()


def contrast(values):
    return sum(r*s*y for (r, s), y in zip(map(controls, range(16)), values)) / F(8)


def port_readout(z, coupling, hidden_ballast=0):
    left = -G / z**2
    right = -G / (z-1)**2
    values = []
    for t in range(16):
        r, s = controls(t)
        m1, m2 = F(11, 10), F(9, 10)
        if s == 1:
            m1 += coupling * F(Q, C**2) + hidden_ballast
        else:
            m2 += coupling * F(Q, C**2) + hidden_ballast
        m_left, m_right = (m1, m2) if r == 1 else (m2, m1)
        # Deliberately overwhelm the tiny interaction with different nuisance terms.
        measured = left*m_left + right*m_right + 2 + t - 3*t**2 + 2*t**3
        measured += r*(3-7*t) + s*(9+5*t)
        values.append(measured)
    return values


def run():
    control_list = [controls(t) for t in range(16)]
    assert all(control_list.count(pair) == 4 for pair in set(control_list))
    null_degrees = []
    for index, degree in enumerate((3, 1, 1)):
        for k in range(degree+1):
            samples = [(1,r,s)[index]*t**k for t,(r,s) in enumerate(control_list)]
            assert contrast(samples) == 0
        null_degrees.append(degree)
    assert contrast([r*s for r,s in control_list]) == 2
    projected = []
    for z in (2, 3):
        true = port_readout(z, 1)
        mimic = port_readout(z, 0, F(Q, C**2))
        assert true == mimic  # Every individual reading, before forming a contrast.
        kernel = G*(F(1, (z-1)**2)-F(1, z**2))
        assert contrast(true) == kernel*F(Q, C**2)
        projected.append(contrast(true))
    head_fraction = F(981,100)*HEIGHT/C**2
    return {
        "assumed_head_m_for_scale_only": HEIGHT,
        "head_energy_over_transported_rest_energy": float(head_fraction),
        "reported_fractional_scale_0p002_over_head_fraction": float(F(2,1000)/head_fraction),
        "matchable_normalisation_shift_if_colocated": str(head_fraction),
        "proposed_cycle_lengths_and_null_drift_degrees": [16, null_degrees],
        "one_MJ_equivalent_kg": float(F(Q,C**2)),
        "two_proposed_port_double_differences_m_s2": list(map(float,projected)),
        "third_metre_port_over_second": str(projected[1]/projected[0]),
        "sum_absolute_contrast_weights": 2,
        "extra_rest_mass_moving_with_the_charged_slot_is_exactly_degenerate": True,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    data = (json.dumps(run(), indent=2)+"\n").encode()
    output = Path(__file__).with_name("independent_results.json")
    if cli.parse_args().check:
        if json.loads(output.read_bytes()) != json.loads(data):
            raise ValueError("Changed stored-energy versus material contrast")
    else:
        output.write_bytes(data)
    print("2257 balanced payload comparison", hashlib.sha256(data).hexdigest()[:12])
