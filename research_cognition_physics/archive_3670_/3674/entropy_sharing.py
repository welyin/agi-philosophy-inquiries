"""Endpoint entropy transfer required to reach the helium-free Planck lower limit."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def thermal_entropic_weight(mass_over_temp, states):
    # s is the sum of binary entropies over occupied/empty single-particle states.
    x = np.linspace(0.0, 60.0, 12001)
    y = np.hypot(x, mass_over_temp)
    z = np.exp(-y)
    integrand = x**2 * (np.log1p(z) + y * z / (1 + z))
    integral = np.sum((integrand[1:] + integrand[:-1]) * np.diff(x)) / 2
    return float(states * 45 / (4 * math.pi**4) * integral)


def calculate():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    n = cfg["neutrino_flavours"]
    neutrino_weight = 7 / 8 * 2 * n
    photon_weight = cfg["photon_polarizations"]
    target_neff = cfg["independent_helium_holdout"]["published_95_interval"][0]
    target_cubed_ratio = (4 / 11) * (target_neff / n)**0.75
    states = cfg["dirac_copies_per_mass"] * cfg["dirac_states_including_antiparticles"]
    output = []
    for temp in cfg["instantaneous_decoupling_temperature_MeV"]:
        charged = sum(thermal_entropic_weight(cfg["reference_electron_mass_MeV"] * k / temp, states)
                      for k in cfg["relative_masses"])
        total_em = photon_weight + charged
        fraction = ((target_cubed_ratio * total_em - photon_weight)
                    / (charged * (target_cubed_ratio + photon_weight / neutrino_weight)))
        final_nu_weight = neutrino_weight + fraction * charged
        final_em_weight = total_em - fraction * charged
        ratio_cubed = (final_nu_weight / neutrino_weight) / (final_em_weight / photon_weight)
        recovered_neff = n * (ratio_cubed * 11 / 4)**(4 / 3)
        assert math.isclose(recovered_neff, target_neff, rel_tol=2e-14)
        assert math.isclose(final_nu_weight + final_em_weight, neutrino_weight + total_em)
        output.append(dict(temperature_MeV=temp, charged_entropy_weight=charged,
                           fraction_of_charged_entropy_to_neutrinos=fraction,
                           checked_final_neff=recovered_neff))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        saved = json.loads((HERE / "entropy_sharing_results.json").read_text(encoding="utf-8"))
        assert len(result) == len(saved)
        for now, old in zip(result, saved):
            assert now.keys() == old.keys()
            assert all(math.isclose(now[k], old[k], rel_tol=3e-13) for k in now)
        print("3674 endpoint entropy accounting passed")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
