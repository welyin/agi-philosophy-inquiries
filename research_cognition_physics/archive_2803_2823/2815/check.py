"""Static, fully gravitating finite receiver housing in the old field units."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent


def load(path):
    return json.loads((BASE / path).read_text(encoding="utf-8-sig"))


def shell(x):
    # Smooth enclosed mass fraction and its x derivative.
    exponent = -1 / x + 1 / (1 - x)
    tail = np.exp(-np.abs(exponent))
    f = np.where(exponent >= 0, 1, tail) / (1 + tail)
    derivative = tail / (1 + tail)**2 * (1 / x**2 + 1 / (1 - x)**2)
    return f, derivative


def static_rack(proper_energy, scale, kappa_old, b, distances, order):
    points, weights = np.polynomial.legendre.leggauss(order)
    x, weights = (points + 1) / 2, weights / 2
    r = b * (1 + x) / 2
    f, df = shell(x)
    def energies(adm):
        mass_length = kappa_old * adm / (8 * math.pi * scale)
        return adm * float(np.sum(weights * df / np.sqrt(1 - 2 * mass_length * f / r)))
    lo, hi = 0., float(proper_energy)
    for _ in range(65):
        middle = (lo + hi) / 2
        if energies(middle) > proper_energy:
            hi = middle
        else:
            lo = middle
    adm = (lo + hi) / 2
    mu = kappa_old * adm / (8 * math.pi * scale)
    mass, mass_prime = mu * f, mu * df * 2 / b
    nu_prime = mass / (r * (r - 2 * mass))
    krho = 2 * mass_prime / r**2
    kpt = krho * r * nu_prime / 2
    radial = -2 * mass / r**3 + 2 * (1 - 2 * mass / r) * nu_prime / r
    tov = krho * nu_prime - 2 * kpt / r
    assert np.max(np.abs(radial)) < 1e-12
    assert np.max(np.abs(tov)) < 1e-12
    assert 0 < adm < proper_energy and abs(energies(adm) - proper_energy) < 1e-9
    assert np.all(krho >= 0) and np.all(kpt <= krho)
    ratio_log = 0.5 * (math.log1p(-2*mu/distances[0]) - math.log1p(-2*mu/distances[1]))
    inner_log_lapse = 0.5 * math.log1p(-2*mu/b) - np.dot(weights, nu_prime)*b/2
    return {
        "proper_energy_old": proper_energy,
        "adm_energy_old": round(adm, 12),
        "binding_deficit_old": round(proper_energy - adm, 12),
        "mu_in_material_chart": mu,
        "compactness_upper": 4*mu/b,
        "tangential_over_density_upper": (4*mu/b) / (4*(1-4*mu/b)),
        "inner_clock_delay_per_unit_time": -math.expm1(inner_log_lapse),
        "exterior_clock_fractional_difference": -math.expm1(ratio_log),
        "external_radial_tidal_magnitude_at_cap_center": 2*mu / distances[1]**3
    }


def calculate():
    args = load("inputs.json")
    kappa = load(args["old_kappa_source"])["calibrated_kappa_in_field_units"]
    assert abs(kappa * 18000 - 1) < 1e-14
    b = args["outer_radius_in_material_chart"]
    assert args["receiver_mode_radius"] <= b * args["hollow_inner_fraction"]
    ell = float(Fraction(args["cap_halfwidth"]))
    margin = args["source_receiver_separation"] - b - 8*ell
    assert margin > 0 and args["first_read_time"] > 8*ell
    cargo = load(args["old_cargo_source"])["cases"]
    scenarios = {}
    for scale in args["length_scales"]:
        branches = []
        for loaded in (0, 1):
            ep = args["old_proper_energy_of_housing_and_carriers_excluding_loaded_levels"] + (
                args["initial_work_level"] + loaded) * args["local_old_gap"]
            finer = static_rack(ep, scale, kappa, b, args["two_exterior_clock_radii"], 160)
            coarser = static_rack(ep, scale, kappa, b, args["two_exterior_clock_radii"], 96)
            assert abs(finer["adm_energy_old"] - coarser["adm_energy_old"]) < 1e-9
            branches.append(finer)
        mean_adm = {
            case["history"]: sum(weight * item["adm_energy_old"]
                for weight, item in zip([1-case["flag"],case["flag"]],branches))
            for case in cargo
        }
        scenarios[str(scale)] = {"branches": branches, "mean_adm_for_flagged_trials": mean_adm}
    assert scenarios["512"]["branches"][0]["compactness_upper"] > 7.99*scenarios["4096"]["branches"][0]["compactness_upper"]
    return {"calibrated_kappa_old": kappa, "cap_receiver_spatial_clearance_lower": margin,
            "direct_device_flux_on_cap": 0, "diagnostics": scenarios}


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key], b[key])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for av, bv in zip(a, b):
            compare(av, bv)
    else:
        assert math.isclose(a, b, abs_tol=3e-11, rel_tol=1e-9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    cli = parser.parse_args()
    computed = calculate()
    if cli.write:
        with (BASE / "results.json").open("x", encoding="utf-8") as out:
            json.dump(computed, out, indent=2)
            out.write("\n")
    if cli.check or not cli.write:
        compare(computed, load("results.json"))
    print("2815 receiver housing PASS")
