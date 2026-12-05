"""Reproduce the selected table/geometry checks without needing figure data."""
from pathlib import Path
import argparse
import hashlib
import json
import math
from statistics import mean, pvariance

HERE = Path(__file__).resolve().parent


def positive_ratio_overlap(lower, upper):
    return [max(lower), min(upper)]


def solve(data):
    law = data["ring_power_law"]
    fit_range = [law["B"] - law["B_minus"], law["B"] + law["B_plus"]]
    exponent_ranges = [fit_range]
    tests = []
    for energy, y, minus, plus, _ in data["lone_wolf"]:
        z = energy / law["anchor_keV"]
        allowed = sorted(math.log(v / law["anchor_y"]) / math.log(z)
                         for v in (y - minus, y + plus))
        envelope = sorted(law["anchor_y"] * z ** b for b in fit_range)
        prediction = law["anchor_y"] * z ** law["B"]
        tests.append({"energy_keV": energy, "yield_fit": y, "prediction": prediction,
                      "fit_yield_bar": [y-minus, y+plus], "power_law_band": envelope,
                      "B_from_this_LW_bar": allowed,
                      "central_in_yield_bar": y-minus <= prediction <= y+plus})
        exponent_ranges.append(allowed)
    joint = positive_ratio_overlap([a for a, _ in exponent_ranges],
                                   [b for _, b in exponent_ranges])
    assert joint[0] < joint[1] and joint[0] > law["B"]
    assert [test["central_in_yield_bar"] for test in tests] == [False, True, True]

    directions = []
    a = data["kinematic_example_mass_ratio"]
    for length in data["ring_distances_cm"]:
        for radius in data["ring_radii_cm"]:
            theta = math.atan2(radius, length)
            ratio = (math.cos(theta) + math.sqrt(a*a - math.sin(theta)**2)) / (a+1)
            recoil_ev = 1000 * data["beam_keV"] * (1 - ratio*ratio)
            transverse = ratio * math.sin(theta)
            axial = 1 - ratio * math.cos(theta)
            assert abs((transverse**2 + axial**2) / a - (1-ratio**2)) < 1e-13
            directions.append({"radius_cm": radius, "distance_cm": length,
                               "neutron_angle_deg": math.degrees(theta),
                               "Si_recoil_cone_polar_angle_deg": math.degrees(math.atan2(transverse, axial)),
                               "point_ray_recoil_eV": recoil_ev})

    step = data["proposed_middle_V"]
    reports = []
    for energy, y, minus, plus, fano in data["ring"] + data["lone_wolf"]:
        recoil = 1000*energy
        n = recoil*y / data["pair_reference_eV"]
        work = n*step
        reports.append({"recoil_eV": recoil, "ideal_mean_pairs": n,
                        "ideal_mean_phonon_eV_at_50V": recoil+work,
                        "ideal_mean_phonon_eV_at_100V": recoil+2*work,
                        "ideal_field_share_at_100V": 2*work/(recoil+2*work),
                        "fixed_recoil_variance_contrast_eV2": step**2 * fano*n})
    example = {}
    family = data["ideal_two_member_example"]
    for label in ("A", "B"):
        states = family["pairs_" + label + "_recoil_eV_and_completed_charges"]
        histograms = [sorted(r + v*n for r,n in states) for v in (0, step, 2*step)]
        variances = [pvariance(h) for h in histograms]
        contrast = (variances[0]+variances[2])/2-variances[1]
        assert abs(contrast-step**2*pvariance(n for _,n in states)) < 1e-9
        assert mean(histograms[1]) == (mean(histograms[0])+mean(histograms[2]))/2
        example[label] = {"spectra_eV": histograms, "variances_eV2": variances}
    assert all(example["A"]["spectra_eV"][i] == example["B"]["spectra_eV"][i] for i in (0,2))
    assert example["A"]["variances_eV2"][1] == 2500 and example["B"]["variances_eV2"][1] == 0
    return {"ring_model_LW_recheck": tests, "joint_printed_bar_B_interval": joint,
            "ray_check": directions, "fixed_true_recoil_ideal_means_and_variances": reports,
            "unresolved_two_population_witness": example}


def rounded(value):
    if isinstance(value, float):
        return float(format(value, ".12g"))
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with (HERE / "inputs.json").open(encoding="utf-8") as handle:
        output = rounded(solve(json.load(handle)))
    content = (json.dumps(output, ensure_ascii=False, indent=2) + "\n").encode()
    target = HERE / "results.json"
    if args.check:
        if target.read_bytes() != content:
            raise SystemExit("stored results differ")
    else:
        target.write_bytes(content)
    print("2514", hashlib.sha256(content).hexdigest()[:12])


if __name__ == "__main__":
    main()
