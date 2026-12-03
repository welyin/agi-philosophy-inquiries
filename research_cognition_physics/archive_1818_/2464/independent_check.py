"""Finite thermal delivery under a measured electron-temperature history."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def fill(t, tau):
    return -np.expm1(-t / np.asarray(tau))


def capture(links, tau, duration):
    return float(np.sum(links * tau * fill(duration, tau)))


def release_bins(links, tau, duration, width):
    decay = np.exp(-width / tau)
    stored = links * tau * fill(duration, tau)
    bins = [float(np.sum(stored * fill(width, tau) * decay**j)) for j in range(3)]
    remaining = float(np.sum(stored * decay**3))
    assert abs(sum(bins) + remaining - sum(stored)) < 2e-14
    return bins


def sig(value):
    return round(float(value), 12)


def test():
    examples = []
    capacities = np.array([.25,.75])
    for wiring in [[.25,.75],[.75,.25]]:
        links = np.array(wiring)
        tau = capacities / links
        assert abs(links @ tau - 1) < 1e-14
        heat = capture(links, tau, 1)
        bins = release_bins(links, tau, 1, 1)
        determinant = bins[0] * bins[2] - bins[1]**2
        tolerance = .002
        det_low = ((bins[0]-tolerance)*(bins[2]-tolerance)
                   - (bins[1]+tolerance)**2)
        examples.append({"lifetimes_over_C_div_G":list(map(sig,tau)),"G_fractions":list(map(sig,links)),
                         "C_fractions_at_same_addresses":list(map(sig,capacities)),
                         "deposited_heat_over_C_theta":sig(heat),
                         "recovered_heat_three_bins_over_C_theta":list(map(sig,bins)),
                         "recovery_determinant_dimensionless":sig(determinant),
                         "determinant_lower_bound_from_nominal_reads_error_0p002":sig(det_low)})
    assert abs(examples[0]['recovery_determinant_dimensionless']) < 1e-12
    assert examples[1]['determinant_lower_bound_from_nominal_reads_error_0p002'] > .004

    # Approach the lower limit at the same finite positive total C and G.
    approach = []
    for tiny in [.1,.01,.001]:
        tau = np.array([tiny, 1/tiny]); p = (1-tiny)/(1/tiny-tiny)
        links = np.array([1-p,p]); assert abs(links@tau-1)<1e-14
        approach.append(sig(capture(links,tau,1)))
    assert approach[-1] < .002

    rng = np.random.default_rng(2464)
    lo, hi = .25, 1.75
    for _ in range(140):
        tau = rng.uniform(lo,hi,5)
        weight = rng.uniform(.1,1.,5); weight /= sum(weight)
        mu = weight@tau
        clock = rng.uniform(.2,4.)
        y = capture(weight,tau,clock)
        low_weight = (hi-mu)/(hi-lo)
        lower = capture(np.array([low_weight,1-low_weight]),np.array([lo,hi]),clock)
        upper = mu*fill(clock,mu)
        assert lower-1e-14 <= y <= upper+1e-14
        bins = release_bins(weight,tau,clock,.7)
        assert bins[0]*bins[2] >= bins[1]**2 - 1e-14

    return {"round":2464,"independent":True,"illustrative_linear_models":examples,
            "fixed_C_and_G_heat_approaching_zero":approach,
            "nominal_absolute_error_per_normalized_bin":.002,
            "gap_between_candidate_capture_in_C_theta":sig(examples[0]['deposited_heat_over_C_theta']-
                                                           examples[1]['deposited_heat_over_C_theta'])}


if __name__ == '__main__':
    cli=argparse.ArgumentParser(); cli.add_argument('--check',action='store_true')
    checking=cli.parse_args().check
    data=(json.dumps(test(),ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
    target=HERE/'independent_results.json'
    if checking or target.exists():
        assert target.read_bytes()==data
    else:
        with target.open('xb') as out:
            out.write(data)
    print('2464 independent',hashlib.sha256(data).hexdigest()[:12])
