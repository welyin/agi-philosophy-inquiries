"""Positive phase-space subboxes and direct unpolarized two-photon quadrature."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def measure(x):
    return x*x / (math.pi**2 * np.expm1(x))


def run():
    cfg = read(HERE / "inputs.json")
    old = read(HERE / cfg["previous_inputs"])
    lo, hi = cfg["photon_energy_over_T"]
    angular = 1 - np.array(cfg["photon_angle_cosine"])[::-1]
    light = old["reference_electron_mass_MeV"]
    heavy = light * max(old["relative_masses"])
    alpha = cfg["fine_structure"]
    t0, t1 = cfg["temperature_window_MeV"]
    # Independent integration of (1/2 incident identity) * du/2 * (1-cos).
    nodes, weights = np.polynomial.legendre.leggauss(24)
    momentum = lo + (nodes+1)*(hi-lo)/2
    prob = weights*(hi-lo)/2 * measure(momentum)
    angle = angular[0] + (nodes+1)*np.diff(angular)[0]/2
    angular_weights = weights*np.diff(angular)[0]/2
    invariant = 2 * momentum[:, None, None] * momentum[None, :, None] * angle

    def shell(mass_over_temperature):
        b = np.sqrt(1-4*mass_over_temperature**2 / invariant)
        kernel = (2*math.pi*alpha**2 / invariant
                  * ((3-b**4)*2*np.arctanh(b) - 2*b*(2-b*b)))
        return float(np.einsum("i,j,k,ijk->", prob, prob, angular_weights*angle, kernel)/4)

    # A genuine lower sum, valid for all three masses and the full window.
    edges = np.linspace(lo, hi, 41)
    angles = np.linspace(*angular, 29)
    slo = 2*edges[:-1,None,None]*edges[None,:-1,None]*angles[:-1]
    shi = 2*edges[1:,None,None]*edges[None,1:,None]*angles[1:]
    beta = np.sqrt(1 - 4*(heavy/t0)**2/slo)
    cross_min = 4*math.pi*alpha**2*beta/shi
    photon_low = np.diff(edges)*measure(edges[1:])
    integral_low = float(np.einsum("i,j,k,ijk->", photon_low,photon_low,
                                   np.diff(angles)*angles[:-1],cross_min)/4)
    empty_low = cfg["min_relative_pair_cross_section"] * integral_low
    target = cfg["target_activity"]
    net_low = (1-target*target)/(1+target)**2 * empty_low
    g = cfg["rho_effective_dof_upper"]
    hmax = math.sqrt(8*math.pi**3/90*g)*t1**2 / cfg["planck_mass_unreduced_MeV"]
    # Per sign and per Dirac copy, in the original finite band:
    # |2B sin(p_i/(2B))| >= (2/pi)|p_i|, with all legs in the original zone.
    nmax = (math.pi/2)**3 * 2/math.pi**2 * t1**3
    derivative_lower = net_low*t0**4 - 3*hmax*nmax
    assert derivative_lower > 0
    seconds = cfg["hbar_MeV_s"] * nmax / derivative_lower
    exact = [[shell(light*r/t) for r in old["relative_masses"]] for t in (t0,2,t1)]
    assert min(min(row) for row in exact) > integral_low
    # Isolated finite photon box at the registered initial temperature:
    # fixed energy normalized by the largest allowed massless-fluid energy.
    temp_initial = cfg["finite_cell_initial_photon_temperature_MeV"]
    return dict(
        shell_T4_QED_by_temperature_mass=exact,
        shell_T4_unblocked_lower_including_matching=empty_low,
        net_T4_lower_at_target=net_low, maximum_H_MeV=hmax,
        number_density_upper_per_sign_MeV3=nmax, maximum_underoccupied_duration_s=seconds,
        maximum_H_times_duration=hmax*seconds/cfg["hbar_MeV_s"],
        ideal_continuum_energy_matched_temperature_floor_MeV=temp_initial*(2/(2+6*3.5))**0.25)


def agrees(actual, reference):
    if isinstance(actual, dict):
        return actual.keys() == reference.keys() and all(agrees(v, reference[k]) for k,v in actual.items())
    if isinstance(actual, list):
        return len(actual)==len(reference) and all(agrees(a,b) for a,b in zip(actual, reference))
    return math.isclose(actual, reference, rel_tol=2e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = run()
    if parser.parse_args().check:
        assert agrees(result, read(HERE/"independent_results.json"))
        print("3676 independent two-photon window and expansion bounds verified")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
