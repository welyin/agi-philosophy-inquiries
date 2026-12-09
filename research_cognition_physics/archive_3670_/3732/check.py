"""Eight solar flux moments, independent structure comparisons and rate-null directions."""
import argparse
import json
import math
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def interval_contact(model, observation):
    theory, dt = model
    measured, minus, plus = observation
    width = minus if measured > theory else plus
    return {
        "prediction": theory,
        "observed": measured,
        "interval_gap_one_width": max(0.0, abs(theory - measured) - dt - width),
        "scale_of_both_widths_at_first_contact": abs(theory - measured) / (dt + width),
    }


def calculate():
    data = load("inputs.json")
    sc, budget = data["scales"], data["solar_budget"]
    conv = 1e4 * sc["MeV_J"]
    mass_kg = sc["GM_sun_m3_s2"] / sc["G_m3_kg_s2"]
    to_drift = (4 * math.pi * sc["AU_m"] ** 2 * sc["julian_year_s"] * 1e14 /
                (mass_kg * sc["c_m_s"] ** 2))
    energies = data["mean_MeV"]
    units = data["units_cm2_s"]

    def energy_parts(flux):
        return [u * n * e * conv for u, n, e in zip(units, flux, energies)]

    f = data["no_luminosity_constraint_eq3_6"]
    flux = f["central"]
    energy = energy_parts(flux)
    total = sum(energy)
    lower = total - sum(energy_parts(f["minus"]))
    upper = total + sum(energy_parts(f["plus"]))
    gamma, wind, infall = (budget[k] for k in ("photon", "wind", "infall"))
    pred_v = [infall[0]-wind[1]-gamma[1]-upper*to_drift,
              infall[1]-wind[0]-gamma[0]-lower*to_drift]
    orbit, orbit_error = budget["EPM2019"]
    obs = data["data_holdouts"]
    models = {}
    for name, m in data["solar_models"].items():
        theory = m["central"]
        model_E = sum(energy_parts(theory))
        half = sum(energy_parts([t*r for t, r in zip(theory, m["relative_width"])]))
        contacts = {key: interval_contact(m[key], obs[key])
                    for key in ("r_CZ", "Y_s", "CNO_event_rate_per_100t_day")}
        contacts["B8_NC_million"] = interval_contact(
            [theory[4], theory[4]*m["relative_width"][4]], obs["B8_NC_million"])
        models[name] = {"flux_W_m2": model_E, "sum_marginal_widths_W_m2": half,
                        "neutrino_drift_magnitude": model_E*to_drift, "holdouts": contacts}

    mh, ml = data["solar_models"].values()
    delta = abs(models["GS98"]["neutrino_drift_magnitude"] -
                models["AGSS09met"]["neutrino_drift_magnitude"])
    wind_low_z = sum(wind)/2
    wind_high_z = wind_low_z - (models["GS98"]["neutrino_drift_magnitude"] -
                                models["AGSS09met"]["neutrino_drift_magnitude"])
    assert wind[0] <= wind_high_z <= wind[1]
    # Respect the steady pp-chain branching budget: two emitted neutrinos per termination.
    # Holding the total neutrino count and total neutrino energy fixed also fixes the heat.
    boron = data["witness_B8_offset"]
    a, b, c = (energies[i] for i in (0, 3, 4))
    beryllium = -boron * (c - a) / (b - a)
    pp = -(boron + beryllium)
    offsets = [pp, 0, 0, beryllium, boron, 0, 0, 0]
    variants = {}
    for sign in (-1, 1):
        revised = [n * u + sign*d for u,n,d in zip(units,flux,offsets)]
        assert min(revised) > 0
        assert revised[0]+revised[1] > revised[2]+revised[3]+revised[4]
        assert abs(sum(offsets)) < 1e-8
        assert abs(sum(d*e for d,e in zip(offsets,energies))) < 1e-7
        variants[str(sign)] = {"B8_cm2_s": revised[4], "Be7_cm2_s": revised[3],
                               "pp_cm2_s": revised[0],
                               "offsets_cm2_s": [sign*d for d in offsets],
                               "energy_W_m2": sum(n*e*conv for n,e in zip(revised, energies))}
    return {"measured_flux_fit":{"branch_W_m2":dict(zip(data["branches"],energy)),
                                 "sum_W_m2":total,"sum_outer_box_W_m2":[lower,upper],
                                 "mass_loss_as_1e14_fraction_per_year":total*to_drift,
                                 "mass_loss_kg_s":4*math.pi*sc["AU_m"]**2*total/sc["c_m_s"]**2},
            "monopole":{"unit":"1e-14/yr", "predicted_window":pred_v,
                        "ephemeris_published_three_width_window":[orbit-orbit_error,orbit+orbit_error],
                        "common_overlap":[max(pred_v[0], orbit-orbit_error), min(pred_v[1], orbit+orbit_error)]},
            "B16_models":models, "contrasts":{"neutrino_drift_difference":delta,
                "wind_for_equal_orbital_rate":{"GS98":wind_high_z,"AGSS09met":wind_low_z},
                "ephemeris_printed_half_width_over_difference":orbit_error/delta,
                "wind_width_over_difference":(wind[1]-wind[0])/delta,
                "convective_boundary_separation_km":
                    abs(mh["r_CZ"][0]-ml["r_CZ"][0])*sc["solar_radius_km_nominal"]},
            "same_total_steady_pp_budget":variants}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    values = calculate()
    if parser.parse_args().check:
        compare = runpy.run_path(str(HERE.parent / "3728" / "check.py"))["compare"]
        compare(values, load("results.json"))
        print("PASS 3732 eight branches, orbital/structure comparison and conserved moments")
    else:
        print(json.dumps(values, indent=2))
