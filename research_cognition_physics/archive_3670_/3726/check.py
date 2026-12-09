"""Thermal-bin robust discrimination in the Rb-bearing Gran Sasso calorimeter."""
import argparse
import json
import math
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def compute():
    spec = read("inputs.json")
    earlier = read(spec["old"])
    source = read(spec["known"])
    integrate = runpy.run_path(str((HERE / spec["old"]).with_name("check.py")))["integrate"]
    assay = spec["assay"]
    rules = spec["design"]
    table = earlier["spectral_data"]["table"]
    q = earlier["branch"]["Q_keV"]
    atoms = (assay["crystal_g"] * assay["rb_ppb"] * 1e-9
             / assay["rb_molar_mass_g_mol"] * assay["NA"] * assay["rb87_atom_fraction"])
    year = earlier["units"]["julian_year_s"]
    decay, lower, upper = earlier["ingrowth_lambda_per_year"]
    activity = atoms * decay / year
    dt = assay["exposure_h"] * 3600
    activity_box = [activity * (1-assay["relative_budget"]) * (1-lower/decay),
                    activity * (1+assay["relative_budget"]) * (1+upper/decay)]
    number = activity * dt
    bad = rules["total_bad_probability"]
    efficiency = rules["min_good_eff"]
    b = rules["max_recorded_background_share"]
    delta = rules["delta_keV"]
    bw = source["crystal"]["intrinsic_Bq"]
    thermal = {}
    for col, label in [(1, "Xi"), (2, "empirical")]:
        total, moment = integrate(table, col, 0, q)
        mean = moment / total
        bins = {}
        for key in ["L", "H"]:
            lo, hi = rules[key+"_keV"]
            probabilities = [integrate(table, col, lo+s, hi-s)[0]/total
                             for s in [delta, 0.0, -delta]]
            tight, nominal, wide = probabilities
            # Bad events may concentrate inside a bin. This allows them to
            # migrate from the lower-bound bin into the upper-bound bin.
            interval = [efficiency * max(0., tight-bad), min(1., wide+bad)]
            bins[key] = {"contracted_nominal_expanded_mass": probabilities,
                         "recorded_probability_outer_box": interval,
                         "ideal_98h_counts": number*nominal}
        l, h = (bins[key]["recorded_probability_outer_box"] for key in ["L", "H"])
        r = [l[0]/(l[0]+h[1]), l[1]/(l[1]+h[0])]
        jkev = 1e3 * earlier["units"]["eV_J"]
        thermal[label] = {"bins": bins, "conditional_signal_fraction": r,
                         "conditional_fraction_with_background": [(1-b)*r[0], (1-b)*r[1]+b],
                         "low_assay_expected_good_union_98h_floor": activity_box[0]*dt*(l[0]+h[0]),
                         "ideal_emitted_electron_power_W_belli": bw*mean*jkev,
                         "ideal_emitted_electron_power_W_lwo": activity*mean*jkev}
    left = thermal["Xi"]["conditional_fraction_with_background"][1]
    right = thermal["empirical"]["conditional_fraction_with_background"][0]
    gap = right-left
    assert gap > 0
    limit = rules["per_candidate_error"]
    trials = math.ceil(2*math.log(1/limit)/gap**2)
    bare_left = thermal["Xi"]["conditional_signal_fraction"][1]
    bare_right = thermal["empirical"]["conditional_signal_fraction"][0]
    bare_gap = bare_right-bare_left
    critical_b = bare_gap/(1+bare_gap)
    crystal_sample = earlier["crystal"]
    assert crystal_sample["n87"][0] * decay / year == bw
    e1, e2, e3 = spec["mean_degeneracy_keV"]
    assert e2 == (e1+e3)/2
    return {"assay":{"bulk_N87_if_representative":atoms, "initial_activity_Bq":activity,
                     "approx_activity_box_Bq":activity_box, "decays_in_98h_nominal":number,
                     "approx_98h_count_box":[x*dt for x in activity_box]},
            "models":thermal, "test":{"decision_boundary":(left+right)/2,
                     "worst_case_gap":gap, "max_background_share_for_strict_gap":critical_b,
                     "fixed_accepted_union_events_sufficient":trials,
                     "one_sided_error_using_that_many":math.exp(-trials*gap*gap/2)},
            "equal_mean_example_keV":e2}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = compute()
    if parser.parse_args().check:
        compare = runpy.run_path(str(HERE.parent/"3725"/"check.py"))["compare"]
        compare(result, read("results.json"))
        print("PASS 3726 isotope assay, two thermal windows, adverse response and background, finite sample")
    else:
        print(json.dumps(result, indent=2))