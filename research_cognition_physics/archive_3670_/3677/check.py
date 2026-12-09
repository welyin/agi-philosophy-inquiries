"""Closed number/energy accounting for photons and six massive Dirac copies."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
NODES, WEIGHTS = np.polynomial.legendre.leggauss(128)
X, WX = (1 + NODES) * 28, WEIGHTS * 28
PHASE_SPACE = 1 / (2 * math.pi**2)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def moments(temperature, fugacity, masses, copies):
    weights = [2] + [4 * n for n in copies]
    species = np.array([0, *masses]) / temperature
    energies = np.hypot(X, species[:, None])
    signs = np.array([-1, 1, 1, 1])[:, None]
    populations = np.array(weights)[:, None] / (np.exp(energies) / fugacity + signs)
    measure = WX * X**2 * PHASE_SPACE * temperature**3
    count = float(np.sum(populations * measure))
    energy = float(temperature * np.sum(populations * energies * measure))
    pressure = float(temperature / 3 * np.sum(populations * X**2 / energies * measure))
    return count, energy, pressure


def increasing_root(function, target, lo, hi):
    assert function(lo) <= target <= function(hi)
    for _ in range(60):
        mid = (lo + hi) / 2
        if function(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def count_in_band(temperature, fugacity, limits):
    low, high = limits
    energy = (low + high + (high - low) * NODES) / 2
    integrand = energy**2 / (np.exp(energy / temperature) / fugacity - 1)
    return float(2 * PHASE_SPACE * (high - low) / 2 * np.dot(WEIGHTS, integrand))


def calculate():
    cfg = load(HERE / "inputs.json")
    band = load(HERE / cfg["spectrum"])
    masses = [band["reference_electron_mass_MeV"] * a for a in band["relative_masses"]]
    temp0 = cfg["initial_temperature_MeV"]
    copies = cfg["final_dirac_copies_at_three_masses"]
    n0, u0, p0 = moments(temp0, 1, masses, cfg["initial_dirac_copies_at_three_masses"])
    nu_u = 7 / 8 * 2 * band["neutrino_flavours"] * math.pi**2 / 30 * temp0**4

    def find_temp(z):
        return increasing_root(lambda t: moments(t, z, masses, copies)[1], u0, 0.1, 10.0)

    def number_at_energy(z):
        return moments(find_temp(z), z, masses, copies)[0]

    z_binary = increasing_root(number_at_energy, n0, 0.03, 1)
    rows = {}
    for label, z in (("binary_only", z_binary), ("with_number_changing", 1)):
        temp = find_temp(z)
        n, u, p = moments(temp, z, masses, copies)
        assert abs(u / u0 - 1) < 2e-12
        if label == "binary_only":
            assert abs(n / n0 - 1) < 2e-12
        counts = [count_in_band(temp, z, limits) for limits in cfg["photon_count_bands_MeV"]]
        rows[label] = dict(T_MeV=temp, z=z, mu_MeV=temp * math.log(z),
                           n_MeV3=n, u_MeV4=u, p_MeV4=p,
                           s_MeV3=(u+p)/temp - n*math.log(z),
                           delta_number_over_initial=n/n0-1, count_ratio=counts[0]/counts[1],
                           counts_MeV3=counts, H_over_initial=math.sqrt((u+nu_u)/(u0+nu_u)),
                           minus_Hdot_over_H_squared=1.5*(1+(p+nu_u/3)/(u+nu_u)))
    assert (u0+p0)/temp0 < rows["binary_only"]["s_MeV3"] < rows["with_number_changing"]["s_MeV3"]
    return dict(initial_n_MeV3=n0, initial_u_MeV4=u0, initial_s_MeV3=(u0+p0)/temp0,
                spectator_neutrino_u_MeV4=nu_u, endpoint=rows)


def close(actual, saved):
    if isinstance(actual, dict):
        return actual.keys() == saved.keys() and all(close(actual[k], saved[k]) for k in actual)
    if isinstance(actual, list):
        return len(actual) == len(saved) and all(close(a,b) for a,b in zip(actual,saved))
    return math.isclose(actual, saved, rel_tol=5e-12, abs_tol=2e-14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = calculate()
    if parser.parse_args().check:
        assert close(result, load(HERE / "results.json"))
        print("3677 closed-energy endpoints verified")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
