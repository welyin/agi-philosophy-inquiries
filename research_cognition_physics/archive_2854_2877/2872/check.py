"""Bound the flight clock, phase and received momentum using one gravitating inventory."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))


def summarize():
    cfg = read("inputs.json")
    units = read(cfg["portal"])
    c = units["physical_light_speed_m_s"]
    hbar = units["hbar_GeV_s"]
    m = read(cfg["mass"])["higgs_mass_GeV"]
    planck = read(cfg["newton"])["planck_energy_GeV"]
    dense_h = read(cfg["full_grid"])["histories"]["narrow"]["initial_H_over_m"] * m / hbar
    beam = read(cfg["beam"])
    p0 = beam["central_momentum_eV"]
    eta = beam["relative_momentum_radius"]
    p_min, p_max = p0 * (1 - eta), p0 * (1 + eta)
    max_mass = cfg["mass_slack_eV"]
    # Includes the loss of longitudinal speed for momenta within the finite source cone.
    speed_defect = 2 * (max_mass / p_min)**2 + 2 * (eta / (1 - eta))**2
    runs = read(cfg["flights"])["runs"]
    side = cfg["box_side_per_long_baseline"] * runs["17"]["common_baseline_km"] * 1000
    rails = read(cfg["rail"])["two_initial_excitations_GeV"]
    sites = read(cfg["tiles"])["histories"]["narrow"]["site_count"]
    work_bank = read(cfg["bank"])["initial_bank_per_site_over_m"] * sites * m
    parked = 2 * rails + work_bank
    # E_max is an upper bound even for coherent flavour preparations.
    pulse = math.hypot(p_max, max_mass) * 1e-9
    density = (parked + pulse) * (hbar * c / side)**3
    sparse_h = math.sqrt(8 * math.pi * density / 3) / planck / hbar
    cap = cfg["positive_H_cap_per_s"]
    assert sparse_h < cap < dense_h
    trials = {}
    for key, run in runs.items():
        ell = run["common_baseline_km"] * 1000 / c
        earliest = math.expm1(1.5 * math.log1p(2 * dense_h * ell)) / (3 * dense_h)
        menus = {}
        for label, rate in (("sparse_inventory", sparse_h), ("budget_cap", cap)):
            x = rate * ell
            u = x / (1 - speed_defect)
            assert u < 0.5
            delay = ell * (speed_defect + u / (2 * (1-u))) / (1-speed_defect)
            path_error = (speed_defect + x) / (1 - speed_defect - x)
            # 0.1 eV bounds all registered eigenmasses and hence every pair splitting.
            angle = (max_mass**2 / (2 * p_min)) * (ell / (hbar * 1e9)) * path_error
            shift = p_max * u
            menus[label] = {
                "group_centre_lateness_upper_s": delay,
                "received_momentum_loss_upper_eV": shift,
                "max_relative_flavour_phase_error_rad": angle,
                "one_probability_error_upper": min(1., angle),
                "old_translation_reference_extra_24dp_over_width": 24 * shift / beam["reference_halfwidth_eV"],
            }
        trials[key] = {"baseline_km":run["common_baseline_km"],"flat_time_s":ell,
                       "dense_first_possible_null_s":earliest,"windows":menus}
        assert earliest > 0.1
        assert menus["budget_cap"]["group_centre_lateness_upper_s"] < ell * beam["relative_time_window"]
        assert menus["budget_cap"]["old_translation_reference_extra_24dp_over_width"] < 1e-6
    return {"initial_dense_H_per_s":dense_h,"box_side_m":side,"parked_total_GeV":parked,
            "standby_bank_GeV":work_bank,"beam_energy_upper_GeV":pulse,
            "initial_sparse_density_cap_GeV4":density,"initial_sparse_H_upper_per_s":sparse_h,
            "allowed_averaged_density_cap_GeV4":3*(planck*hbar*cap)**2/(8*math.pi),
            "trials":trials}


def verify(actual, recorded):
    if isinstance(actual, dict):
        assert actual.keys() == recorded.keys()
        for key in actual:
            verify(actual[key], recorded[key])
    else:
        assert math.isclose(actual, recorded, rel_tol=2e-12, abs_tol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = summarize()
    if args.check:
        verify(result, read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("2872 clock, density and phase PASS")

