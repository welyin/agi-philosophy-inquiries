"""An energy-weighted quadrupole budget and a finite-frequency tidal response in SI time."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAU = 2 * math.pi


def read(name):
    return json.loads((HERE / name).read_bytes())


def evaluate():
    cfg = read("inputs.json")
    prior = read(cfg["previous_inputs"])
    reduced = read(cfg["previous_results"])
    radius = prior["lola_reference_km"]
    gravity_rate2 = prior["lunar_mu_km3_s2"] / radius**3
    measured = reduced["rescaled_k2"]
    error = reduced["rescaled_k2_error"]
    omega = TAU / (86400 * cfg["monthly_period_days"])
    inertia, inertia_error = cfg["solid_normalized_mean_moment"]
    solid = (inertia + inertia_error) * (prior["mean_topographic_reference_km"] / radius)**2
    possible_fluid = (2 / 3 * cfg["model_family_combined_core_mass_fraction_max"]
                      * (cfg["model_family_core_radius_max_km"] / radius)**2)
    budgets = {"positive_spherical_mass_in_radius_R": 2/3, "published_core_family_upper": solid + possible_fluid}
    scenarios = {}
    for model, cap in budgets.items():
        scenarios[model] = {}
        for label, k in (("central", measured), ("k_less_one_reported_error", measured - error)):
            osc_scale = 3 * cap * gravity_rate2 / k
            upper = math.sqrt(omega**2 + osc_scale) * 1000 / TAU
            cuts = {str(c): 1 - osc_scale / ((TAU*c/1000)**2 - omega**2)
                    for c in cfg["frequency_cuts_mHz"]}
            assert all(0 < val < 1 for val in cuts.values())
            scenarios[model][label] = {"support_ceiling_mHz": upper, "minimum_net_in_phase_fractions": cuts}

    # Different normalized positive spectral measures use the same mass moment and Love response.
    fixed_moment = .393
    susceptibility_per_strength = measured / (3 * fixed_moment * gravity_rate2)
    test_rate = TAU * cfg["extra_test_frequency_mHz"] / 1000
    examples = []
    for pair in cfg["example_witness_modes_mHz"]:
        low, high = [TAU * val / 1000 for val in pair]
        def kernels(freq):
            return 1/(low**2-freq**2), 1/(high**2-freq**2)
        kl, kh = kernels(omega)
        weight = (susceptibility_per_strength-kh)/(kl-kh)
        assert 0 < weight < 1
        assert math.isclose(weight*kl+(1-weight)*kh, susceptibility_per_strength)
        tl, th = kernels(test_rate)
        examples.append({"modes_mHz": pair, "fraction_of_total_strength_in_low_mode": weight,
                         "k_at_second_frequency": 3*fixed_moment*gravity_rate2*(weight*tl+(1-weight)*th)})
    assert abs(examples[0]["k_at_second_frequency"]-examples[1]["k_at_second_frequency"]) > .001
    # Uniform, incompressible sphere. In units GM/R^3 = 1 and C/MR^2 = 2/5.
    kelvin_squared = 4/5
    static_k = 3*(2/5)/kelvin_squared
    assert math.isclose(static_k, 1.5)
    return {"monthly_frequency_mHz": 1000*omega/TAU, "k2_in_phase_used": measured,
            "normalized_total_moment_upper": budgets, "scenarios": scenarios, "distinct_spectral_witnesses": examples,
            "incompressible_sphere": {"static_geodetic_k2": static_k, "kelvin_frequency_squared_in_GM_over_R3": kelvin_squared}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    path = HERE / "results.json"
    serialized = json.dumps(evaluate(), indent=2) + "\n"
    if parser.parse_args().check:
        assert json.loads(serialized) == json.loads(path.read_bytes())
        print("3293 quadrupole inertia budgets, bounds and two-spectrum witnesses verified")
    else:
        path.write_text(serialized, encoding="utf8")
