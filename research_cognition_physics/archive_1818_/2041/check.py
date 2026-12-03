"""Radiation energy versus first-harmonic attenuation at known path separations."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def close(value, reference):
    np.testing.assert_allclose(value, reference, atol=2e-12, rtol=0)


def rounded(value):
    return round(float(value), 10)


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    hc = cfg["exact_SI_h_Js"]*cfg["exact_SI_c_m_per_s"]/cfg["exact_SI_joule_per_eV"]
    separation = cfg["geometry_example_dmax_um"]*1e-6
    cost = hc/(2*separation)  # pi*hbar*c / d
    frequencies = np.linspace(0.0001, 16*math.pi, 20000)
    penalty = 1-np.sinc(frequencies/math.pi)
    assert np.all(penalty <= frequencies/math.pi+1e-14)
    close(1-np.sinc(1), 1)
    # For a separately certified low-frequency cut use the true global maximum
    # of 1-sinc, attained in the first negative lobe where x cos x = sin x.
    lo, hi = math.pi, 1.5*math.pi
    for _ in range(64):
        mid = (lo+hi)/2
        if mid*math.cos(mid)-math.sin(mid) < 0:
            lo = mid
        else:
            hi = mid
    peak = (lo+hi)/2
    largest_penalty = 1-np.sinc(peak/math.pi)
    assert np.max(penalty) <= largest_penalty+1e-14
    data = cfg["heating_power_W_and_visibility_percent"]
    initial = data[0][1]
    observations = {}
    for power, visibility in data[1:]:
        if visibility == 0:
            observations[str(power)] = {"printed_zero":True, "log_bound_eV":None}
            continue
        ratio = visibility/initial
        attenuation = -math.log(ratio)
        minimum = cost*attenuation
        energy = cfg["conditional_new_calorimeter_example_eV"]
        central = max(0, 2*minimum-energy)
        observations[str(power)] = {"printed_ratio":rounded(ratio), "log_attenuation":rounded(attenuation),
            "independent_radiation_minimum_eV":rounded(minimum),
            "jointly_isotropic_finite_packets_minimum_eV":rounded(cost*(1-ratio)),
            "central_half_window_minimum_eV_given_example_total":rounded(central),
            "minimum_eV_if_all_photons_exceed_separate_cut":rounded(
                max(minimum, cfg["conditional_minimum_photon_energy_example_eV"]*attenuation/largest_penalty))}

    # Explicit extremizers include a packet mixture and Poisson statistics.
    mean_count = 0.75
    series = sum(math.exp(-mean_count)*mean_count**m/math.factorial(m)*float(np.sinc(1))**m
                 for m in range(60))
    close(series, math.exp(-mean_count))
    linear = (1-mean_count)+mean_count*float(np.sinc(1))
    close(linear, 0.25)
    # Same mean radiated energy and time distribution, two spectral choices.
    concentrated = math.exp(-mean_count*(1-float(np.sinc(1))))
    harder = math.exp(-mean_count/2*(1-float(np.sinc(2))))
    # Equal energy and equal mean number, but radiate at the path crossing.
    crossing = math.exp(-mean_count*(1-float(np.sinc(0))))
    return {"coefficient_eV_at_reference_separation":rounded(cost),
            "dimensionless_sinc_penalty_peak":[rounded(peak),rounded(largest_penalty)],
            "conditional_on_geometry_and_baseline":observations,
            "same_mean_energy_examples":{"poisson_first_energy":rounded(concentrated),
                "poisson_twofold_energy_half_rate":rounded(harder), "poisson_at_path_crossing":rounded(crossing),
                "one_budgeted_emission_with_probability_three_quarters":rounded(linear)}}


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(run(), indent=2)+"\n").encode()
    path = HERE/"results.json"
    if args.check:
        if path.read_bytes()!=data:
            raise SystemExit("2041 energy or geometry numbers changed")
    else:
        path.write_bytes(data)
    print("2041", hashlib.sha256(data).hexdigest()[:12])
