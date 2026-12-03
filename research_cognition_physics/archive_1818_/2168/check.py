"""Reproduce cross-projectile transfer, response constraints and prompt electron windows."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def calculate():
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    proton = data["experiments"]["orihara"]["sigma_mb_per_sr"]
    he = data["experiments"]["frekers"]
    triton, stat = he["sigma_mb_per_sr"], he["stat_mb_per_sr"]
    gain = triton[0] / proton[0]
    predictions = [v * gain for v in proton[1:]]
    discrepancies = [pred / v for pred, v in zip(predictions, triton[1:], strict=True)]
    ratio = discrepancies[0]
    tolerance = (math.sqrt(ratio) - 1) / (math.sqrt(ratio) + 1)
    assert math.isclose(ratio * ((1 - tolerance) / (1 + tolerance)) ** 2, 1)
    proton_share = proton[1] / (proton[0] + proton[1])
    triton_share = triton[1] / (triton[0] + triton[1])
    migration = proton_share - triton_share
    he_max_share = (triton[1] + stat[1]) / (triton[0] - stat[0] + triton[1] + stat[1])
    assert math.isclose((1 - proton_share) + migration, 1 - triton_share)

    weights = he["cr_weights_relative"]
    enhancements = {}
    for name, vector in (("unconverted_pn", proton), ("unconverted_He", triton),
                         ("published_model_BGT", he["BGT"])):
        enhancements[name] = dot(weights, vector[1:]) / vector[0]
    w = data["null_witness_example"]
    hidden = [dot(row, w["dark_vector"]) for row in w["kernels"]]
    test = dot(w["unmeasured_kernel"], w["dark_vector"])
    assert hidden == [0, 0] and test == 1

    design = data["prospective"]
    previous = json.loads((HERE / design["prior_bound_file"]).read_text(encoding="utf-8"))
    bound = previous["spin_resolved_bounds"]["all_nucleons"]
    q_mass = data["experiments"]["q_mass"]["Q_keV"]
    energies = design["Cr_lines_keV"]
    levels = design["three_allowed_levels_keV"]
    branches = {str(level): [round(e - q_mass - level, 3) if e - q_mass >= level else None
                             for e in energies] for level in levels}
    gs = branches["0"]
    competitors = [v for level in levels[1:] for v in branches[str(level)] if v is not None]
    distances = [min(abs(e - v) for e in pair for v in competitors)
                 for pair in (gs[:2], gs[2:])]
    assert all(d > 140 for d in distances)
    return {
        "sigma_units": "mb/sr",
        "training_gain_He_per_pn": gain,
        "triton_175_500_predicted_from_ground": predictions,
        "predicted_over_measured": discrepancies,
        "minimum_common_relative_box_for_four_central_cells_to_fit_175": tolerance,
        "nearby_pair_175_population": [proton_share, triton_share],
        "sharp_minimum_two_bin_relabelling_mass": migration,
        "min_relabelling_if_only_He_varies_by_printed_one_width": proton_share - he_max_share,
        "Cr_excited_enhancement_relative_to_ground": enhancements,
        "prompt_centres_before_atomic_and_recoil_corrections_keV": branches,
        "nearest_excited_centre_keV_for_low_and_high_ground_groups_in_three_branch_class": distances,
        "two_kernel_null_test": {"existing_amplitudes": hidden, "held_out_amplitude": test},
        "weak_one_body_prior": bound,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = json.dumps(calculate(), ensure_ascii=False, indent=2)
    path = HERE / "results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != json.loads(raw):
            raise SystemExit("Stored result differs")
    else:
        path.write_text(raw + "\n", encoding="utf-8")
    sig = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    print(f"2168 main PASS {sig}")


if __name__ == "__main__":
    main()
