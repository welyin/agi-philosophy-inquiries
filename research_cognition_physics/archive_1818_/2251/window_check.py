"""Finite-window null tests for a charged exchange with two output resonators."""
import argparse
import hashlib
import json
from math import expm1
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
KA, KB = .526, .451  # measured energy leak rates in ns^-1 (Peugeot et al.)


def capped_mean(k, length):
    return -expm1(-k*length)/k


def rounded(x):
    return round(float(x), 9) + 0.


def run():
    # A source history spanning the start and end of a window [0,T).
    triggers = np.array([-4, -1, 0, 1, 2, 3, 6, 8])
    arrivals_a = triggers + np.array([1, 2, 2, 4, 1, 5, 2, 3])
    arrivals_b = triggers + np.array([5, 7, 3, 5, 1, 2, 1, 4])
    def count(times, length):
        return int(np.count_nonzero((times >= 0) & (times < length)))
    def stored(arrivals, moment):
        return int(np.count_nonzero((triggers < moment) & (arrivals >= moment)))
    endpoints = []
    for length in range(1, 13):
        j = count(triggers, length)
        ca, cb = count(arrivals_a, length), count(arrivals_b, length)
        for arrival, nc in ((arrivals_a, ca), (arrivals_b, cb)):
            assert j - nc == stored(arrival, length) - stored(arrival, 0)
        endpoints.append([length, j, ca, cb])
    windows = {}
    nodes, weights = np.polynomial.legendre.leggauss(40)
    rng_ratio = abs(1/KA-1/KB)
    for length in (2., 10., 50.):
        ca, cb = capped_mean(KA, length), capped_mean(KB, length)
        variance_per_rate = 2*(KB*ca + KA*cb)/(KA+KB)
        # Independent Poisson parents, one exponential delay in each arm.
        # The overlap of two windows shifted by x is (T-|x|)_+.
        times = length*(1+nodes)/2
        density_both_signs = KA*KB/(KA+KB)*(np.exp(-KA*times)+np.exp(-KB*times))
        overlap = length/2*weights @ ((length-times)*density_both_signs)
        assert np.isclose(2*(length-overlap), variance_per_rate, atol=1e-11)
        common_clock = 2*capped_mean(1/rng_ratio, length)
        eta_a, eta_b = .8, .6
        with_losses = (eta_a+eta_b-2*eta_a*eta_b)*length+eta_a*eta_b*variance_per_rate
        assert np.isclose(with_losses, (eta_a+eta_b)*length-2*eta_a*eta_b*overlap)
        windows[str(int(length))] = {
            "A_minus_B_variance_per_parent_rate_in_ns": rounded(variance_per_rate),
            "charge_minus_A_variance_per_parent_rate_in_ns": rounded(2*ca),
            "charge_minus_B_variance_per_parent_rate_in_ns": rounded(2*cb),
            "A_minus_B_common_wait_same_local_rates_in_ns": rounded(common_clock),
            "A_minus_B_with_independent_detection_efficiencies_0.8_and_0.6_in_ns": rounded(with_losses)}
    return {"event_ledger_window_charge_A_B": endpoints,
            "energy_leak_rates_in_inverse_ns": [KA,KB], "test_windows_in_ns": windows,
            "unsaturated_storage_or_extra_ports_need_independent_readout": True}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    blob = (json.dumps(run(), indent=2)+"\n").encode()
    path = HERE/"window_results.json"
    if cli.parse_args().check:
        if json.loads(path.read_bytes()) != json.loads(blob):
            raise ValueError("finite window ledger changed")
    else:
        path.write_bytes(blob)
    print("2251 window", hashlib.sha256(blob).hexdigest()[:12])
