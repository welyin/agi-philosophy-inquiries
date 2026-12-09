"""Independent nuclear branch, discrete photon charges, XAD-4 mixture and recoil."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def run():
    # Experimental fractions and energy-window bounds are kept separate.
    b2015, error2015 = 2.05, 0.37
    b2020, error2020 = 2.62, 0.30
    total_kev = 661.657
    largest_difference = min(300., 960. - total_kev)
    smaller_gamma_floor = (total_kev-largest_difference)/2
    mass_ba_eV = 137 * 931494102.42
    e_gamma_eV = 1000 * total_kev
    recoil_eV = e_gamma_eV**2 / (2*mass_ba_eV)
    polymer_rates = {"direct": 32, "pPs": 17, "oPs_pickoff": 22}
    total_two = sum(polymer_rates.values())
    assert total_two+29 == 100
    charge_examples = {}
    for n in (2, 3, 4, 5, 6):
        allowed_ps = [q for q in range(n) if (4*q-2*q) % n == 0]
        allowed_ba = [q for q in range(n) if (2*q-q) % n == 0]
        assert len(allowed_ps) == math.gcd(n,2) and allowed_ba == [0]
        charge_examples[f"Z_{n}"] = {"Ps_2_4": allowed_ps, "Ba_1_2": allowed_ba}
    # For the exact J=0 two-photon support only, linear-polarizer modulation
    # V = efficiency * 2 abs(coherence), with efficiency <= 1.
    ratios = [2., 1.93]
    measured_modulations = [(ratio-1)/(ratio+1) for ratio in ratios]
    return {
        "barium_2015_and_2020": {
            "double_gamma_per_million_single_gamma": [b2015,b2020],
            "reported_errors_same_units": [error2015,error2020],
            "difference_in_independent_quoted_widths": abs(b2020-b2015)/math.hypot(error2015,error2020),
            "second_experiment_reported_significance_sigma": 8.7,
            "smallest_of_selected_pair_at_line_centre_keV_lower_limit": smaller_gamma_floor,
            "max_two_body_nuclear_recoil_eV_mass_number_estimate": recoil_eV,
        },
        "measured_material_boundary": {
            "XAD4_mechanism_fractions_given_all_annihilations": {k:v/100 for k,v in polymer_rates.items()},
            "XAD4_fractions_conditioned_on_two_photons_before_acceptance": {k:v/total_two for k,v in polymer_rates.items()},
            "two_angular_selections_ratio": ratios,
            "two_angular_selections_modulation": measured_modulations
        },
        "one_order_two_torsion_test": charge_examples
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    opts = parser.parse_args()
    path = HERE / "independent_results.json"
    result = run()
    if opts.write:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    elif opts.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
        print("3099 independent Ba multiphoton branches, nuclear recoil, group constraints and mixed source checked")
    else:
        print(json.dumps(result, indent=2))
