"""Rigid optical carrier, mechanical backaction and transverse overlap moments."""
import argparse
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent


def observables(weights, waist_um):
    u = np.array(weights, dtype=float)
    n = len(u)
    first = np.mean(u)
    second = np.mean(u**2)
    return {
        "fractional_carrier_mean": first,
        "per_atom_axial_heating_weight": second,
        "rigid_cm_fraction_of_bright_norm_squared": first**2 / second,
        "inverse_participation_atom_number": n * second**2 / np.mean(u**4),
        "site_radii_um": sorted(set(np.round(waist_um * np.sqrt(-np.log(u)/2), 9))),
        "max_fraction_of_heating_on_one_atom": max(u**2) / (n * second),
    }


def evaluate():
    c = 299792458
    l = 780e-9
    life = 26.25e-9
    waist = 25e-6
    length = 250e-6
    vol = np.pi * waist**2 * length / 4
    cyclic = np.sqrt(3 * c * l**2 / (8 * np.pi * vol * life)) / (2 * np.pi * 1e6)
    results = {
        "cycling_ideal_MHz": cyclic,
        "linear_unresolved_D2_MHz_same_geometry": cyclic * np.sqrt(2/3),
        "intensity_ratio_corresponding_to_12p4_MHz_if_cycling_and_no_other_loss": (12.4 / cyclic)**2,
        "mode_volume_m3": vol,
        "Purdy2010_point_particle_lower_gradient_square_at_max_rigid_slope": 0.77**2,
    }
    n = 4000
    mean = 0.9
    mix = np.repeat([0.8, 1.0], n//2)
    prepared = np.full(n, mean)
    variants = {
        "uniform": prepared, "two_rings": mix,
        "symmetric_local_forces": np.repeat([0.85, 0.95], n//2),
        "asymmetric_local_forces": np.repeat([mean - 0.05*np.sqrt(3), mean + 0.05/np.sqrt(3)],
                                             [n//4, 3*n//4]),
    }
    records = {name: observables(values, waist*1e6) for name, values in variants.items()}
    for angle in np.linspace(0, np.pi, 61):
        pulls = [np.mean(values * np.sin(angle)**2) for values in variants.values()]
        np.testing.assert_allclose(pulls, mean*np.sin(angle)**2, atol=3e-15)
    x, y = [records[name] for name in ["symmetric_local_forces", "asymmetric_local_forces"]]
    np.testing.assert_allclose(x["per_atom_axial_heating_weight"], y["per_atom_axial_heating_weight"])
    assert abs(x["inverse_participation_atom_number"] - y["inverse_participation_atom_number"]) > 1
    ratio = np.mean(mix**2) / np.mean(prepared**2)
    np.testing.assert_allclose(ratio, 1 + (1-mean)*(mean-0.8)/mean**2)
    results.update({
        "registered_examples": records,
        "two_rings_over_uniform_axial_heating": ratio,
        "max_excess_heating_fraction_if_intensity_0p8_to_1p0_and_mean_0p9": ratio - 1,
        "thermal_Gaussian_2D_over_uniform_axial_heating_at_fixed_mean": 1/(mean*(2-mean)),
        "unrestricted_positive_envelope_upper_over_uniform_at_0p9": 1/mean,
    })
    return results


def compare(measured, expected):
    if isinstance(measured, dict):
        assert measured.keys() == expected.keys()
        for k, value in measured.items():
            compare(value, expected[k])
    else:
        np.testing.assert_allclose(measured, expected, atol=1e-10, rtol=1e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results_path = BASE / "independent_results.json"
    results = evaluate()
    if args.check:
        compare(results, json.loads(results_path.read_text(encoding="utf-8")))
        print("PASS: frozen carrier, transverse moments and mechanical participation")
    else:
        results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(results, indent=2))
