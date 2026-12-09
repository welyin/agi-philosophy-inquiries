"""Finite harmonic references on a measurable blocked/unblocked hard-core bond."""
import json
import sys
from math import exp, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OMEGA = exp(0.5)
COPIES = 8


def poisson(mean, levels):
    p = np.empty(levels)
    p[0] = exp(-mean)
    for j in range(1, levels):
        p[j] = p[j-1]*mean/j
    return p


def internal(s, degree):
    squared = s*s*exp(1-s*s)
    return (1-sqrt(1+4*degree*squared))/2


def projected(s):
    return OMEGA*exp(-COPIES*s*s/2)


def finite_line(s, lock, levels=80):
    weights = poisson(COPIES*s*s/2, levels)
    exc = lock*np.arange(1, levels)
    lo, hi = 0., 2*OMEGA*weights[0]
    for _ in range(55):
        mid = (lo+hi)/2
        residual = mid*(1+2*OMEGA*np.sum(weights[1:]/(exc-mid)))-2*OMEGA*weights[0]
        if residual > 0:
            hi = mid
        else:
            lo = mid
    return (lo+hi)/2


def bulk(s, lock=None):
    edge = 2*projected(s) if lock is None else finite_line(s, lock)
    return 3*edge + internal(s, 6)


def minimize(fn):
    # Uniform strain, trial minimum on [1,1.3]; the global proof is cited separately.
    lo, hi = 1., 1.3
    for _ in range(55):
        x, y = (2*lo+hi)/3, (lo+2*hi)/3
        if fn(x) <= fn(y):
            hi = y
        else:
            lo = x
    s = (lo+hi)/2
    return s, fn(s)


def exact_bond(s, lock, time):
    weights = poisson(COPIES*s*s/2, 70)
    record = np.sqrt(weights)
    eig, states = np.linalg.eigh(np.diag(lock*np.arange(len(weights)))+
                                 2*OMEGA*np.outer(record, record))
    strengths = states[0]**2
    imbalance = np.dot(strengths, np.cos(time*eig))
    assert abs(finite_line(s, lock)-eig[0]) < 3e-12
    return {"first_transition":eig[0], "elastic_weight":strengths[0],
            "first_satellite_energy":eig[1], "first_satellite_weight":strengths[1],
            "transfer_probability":(1-imbalance)/2}


def blind_bond(s, lock, cutoff):
    # In the common midpoint oscillator basis the atom left/right switches the sign
    # of the linear term. Combined reflection splits the matrix into two parities.
    shift = sqrt(COPIES)*s/2
    levels = np.arange(cutoff)
    diag = lock*(levels+shift**2)+OMEGA
    off = -lock*shift*np.sqrt(levels[1:])
    base = np.diag(diag)+np.diag(off, 1)+np.diag(off, -1)
    parity = OMEGA*np.diag((-1.)**levels)
    return [np.linalg.eigvalsh(base-parity)[0], np.linalg.eigvalsh(base+parity)[0]]


def compute():
    spacing, optimum = minimize(bulk)
    deficit_margin = internal(1, 5)-optimum
    s = 1.
    distribution = poisson(COPIES*s*s, 85)
    projected_line = 2*projected(s)
    half_cycle = np.pi/projected_line
    response = {}
    for multiple in (5, 20, 100):
        lock = OMEGA*multiple
        new_spacing, trial = minimize(lambda x: bulk(x, lock))
        rho = 1-2/multiple
        ds = 1e-4
        curvature = (bulk(new_spacing+ds, lock)+bulk(new_spacing-ds, lock)-2*trial)/ds**2
        force = -(bulk(s+ds, lock)-bulk(s-ds, lock))/(2*ds)
        actual = exact_bond(s, lock, half_cycle)
        blind = blind_bond(s, lock, 55)
        shifted = blind_bond(s, lock, 70)
        assert np.max(np.abs(np.array(blind)-shifted)) < 1e-11
        assert abs(finite_line(new_spacing, lock, 45)-finite_line(new_spacing, lock, 80)) < 2e-12
        response[str(multiple)] = {"s_uniform_trial":new_spacing, "bulk_trial_energy":trial,
                     "strain_curvature_per_s_squared":curvature, "force_per_s_at_1":force,
                     "deficient_particle_fraction_upper":max(0, (trial-rho*optimum+2*(1-rho))/(rho*deficit_margin)),
                     "gate_projector_readout_at_1":actual,
                     "blind_parent_single_bond_low_pair":blind,
                     "blind_parent_odd_even_gap":blind[1]-blind[0]}
    return {"Omega":OMEGA,"s_projected":spacing,"bulk_projected":optimum,
            "missing_neighbor_margin":deficit_margin,
            "flat_diagonal_force_at_one":0.,
            "projected_force_per_s_at_one":6*COPIES*projected(1),
            "blind_sudden_reference_at_one":{"zero_excitation_weight":distribution[0],
                  "seven_quanta_weight":distribution[7], "eight_quanta_weight":distribution[8],
                  "levels_to_include_99_percent":int(np.searchsorted(np.cumsum(distribution),0.99))+1,
                  "mean_after_hop":float(distribution@np.arange(len(distribution)))},
            "projected_bond_splitting_at_one":projected_line,
            "transfer_time_same_for_all_locks":half_cycle,
            "actual_finite_lock_over_Omega":response}


def check(a,b):
    if isinstance(a, dict):
        assert a.keys()==b.keys()
        for key in a:
            check(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,rtol=8e-7,atol=3e-7)


if __name__ == "__main__":
    results = compute()
    path = HERE/"independent_results.json"
    if "--check" in sys.argv:
        check(results, json.loads(path.read_text(encoding="utf8")))
        print("3578 independent OK")
    else:
        path.write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
