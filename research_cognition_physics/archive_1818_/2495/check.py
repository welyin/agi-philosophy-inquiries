"""Push all archived 2493 receipts through a balanced, finite-baseline mass readout."""
import argparse
import hashlib
import json
from math import comb, dist, fsum, isclose, pi
from pathlib import Path


HERE = Path(__file__).resolve().parent
CASES = ("joint_at_0", "joint_at_pi", "joint_fully_logged")


def probabilities(single, joint):
    values = [1 - 2 * single + joint, single - joint, single - joint, joint]
    assert min(values) >= -1e-9 and isclose(fsum(values), 1, abs_tol=1e-14)
    return values


def weights(rows, key):
    totals = [0.0] * 4
    for row in rows:
        k = row["k"]
        # Exact pre-registered binomial weights, with the archived table as a check.
        weight = comb(8, k) * 3 ** (8 - k) / 4 ** 8
        assert isclose(weight, row["probability"], rel_tol=2e-9)
        local = probabilities(row["single"], row[key])
        for j in range(4):
            totals[j] += weight * local[j]
    assert isclose(fsum(totals), 1)
    return totals


def positions(strokes, params):
    a = params["arm_radius_m"]
    h = params["half_vertical_separation_m"]
    # Cardinal directions for upper/lower rods, including doubled turns.
    axis = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    beads = []
    for direction in (1, -1):
        dx, dy = axis[(direction * strokes) % 4]
        for tip in (-1, 1):
            beads.append((tip * a * dx, tip * a * dy, direction * h))
    assert all(fsum(bead[i] for bead in beads) == 0 for i in range(3))
    return beads


def gradient(strokes, b, cfg):
    beads = positions(strokes, cfg)
    ell = cfg["gradiometer_baseline_m"]
    gm = cfg["mass_per_bead_kg"] * cfg["G_m3_per_kg_s2"]
    partials = []
    for axis in (0, 1):
        readings = []
        for offset in (-ell / 2, ell / 2):
            probe = [0, 0, b]
            probe[axis] = offset
            readings.append(gm * fsum((bead[axis] - probe[axis]) / dist(bead, probe)**3
                                     for bead in beads))
        partials.append((readings[1] - readings[0]) / ell)
    return partials[0] - partials[1]


def evaluate():
    info = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    src = json.loads((HERE / info["previous"]).read_text(encoding="utf-8"))
    cfg = info["model_parameters"]
    tables = {case: weights(src["all_shells"], case) for case in CASES}
    assert all(isclose(sum(row[2:]), sum(tables[CASES[0]][2:]), abs_tol=2e-10)
               for row in tables.values())
    contrast = tables[CASES[0]][3] - tables[CASES[1]][3]
    assert isclose(contrast, src["contrast_all_starts"], abs_tol=1e-10)
    assert isclose(contrast, 1 / (12 * pi**2), abs_tol=1e-10)
    local_additive_readout = (1, 3, 6, 8)
    outputs = [fsum(p * value for p, value in zip(row, local_additive_readout))
               for row in tables.values()]
    assert max(outputs) - min(outputs) < 2e-12
    a, h = cfg["arm_radius_m"], cfg["half_vertical_separation_m"]
    gm = cfg["mass_per_bead_kg"] * cfg["G_m3_per_kg_s2"]
    instruments = []
    for b in (cfg["probe_height_m"], 2 * cfg["probe_height_m"]):
        gains = [gradient(turns, b, cfg) for turns in (0, 1, 1, 2)]
        K = gains[0]
        assert max(abs(gain - sign * K) for gain, sign in zip(gains, (1,-1,-1,1))) < 1e-22
        point = 6 * gm * a * a * fsum((a*a + (b-z)**2)**-2.5 for z in (-h,h))
        means = {key: fsum(p * gain for p, gain in zip(row, gains)) for key, row in tables.items()}
        assert isclose(means[CASES[2]] / K, 2/9, abs_tol=2e-10)
        diff = means[CASES[0]] - means[CASES[1]]
        fixed_window = means[CASES[0]] - means[CASES[2]]
        assert isclose(diff, 4 * K * contrast, rel_tol=2e-11)
        assert isclose(fixed_window / K, 1 / (6 * pi**2), abs_tol=2e-10)
        instruments.append({"height_m": b, "point_K_s^-2": point,
                            "four_finite_baseline_gains_s^-2": gains, "means_s^-2": means,
                            "means_over_finite_K": {k:v / K for k,v in means.items()},
                            "fixed_window_coarse_minus_fine_s^-2": fixed_window,
                            "phase_contrast_s^-2": diff})
    selected = src["selected_shell"]
    return {"round": 2495, "all_starts": {"tables_in_00_01_10_11_order": tables,
            "single_rate":sum(tables[CASES[0]][2:]),"joint_contrast":contrast,
            "gravity_contrast_per_finite_K":4*contrast,
            "fully_logged_phase_contrast":0, "separate_additive_transfer_difference":0},
            "selected_k2": {"original_fraction":selected["probability"],
                            "conditional_contrast_per_K":4*selected["contrast"],
                            "all_launch_contribution_per_K":4*selected["all_start_contribution"]},
            "mass_kg":4*cfg["mass_per_bead_kg"],"mass_first_moment_all_axes":0,
            "instruments":instruments,
            "holdout_second_over_first":instruments[1]["phase_contrast_s^-2"] / instruments[0]["phase_contrast_s^-2"]}


def rounded(obj):
    if isinstance(obj, float):
        return float(format(obj, ".10g"))
    if isinstance(obj, list):
        return [rounded(item) for item in obj]
    if isinstance(obj, dict):
        return {key:rounded(value) for key,value in obj.items()}
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = (json.dumps(rounded(evaluate()), indent=2, sort_keys=True) + "\n").encode()
    path = HERE / "results.json"
    if args.check:
        if result != path.read_bytes():
            raise SystemExit("2495 result mismatch")
    else:
        path.write_bytes(result)
    print("2495", hashlib.sha256(result).hexdigest()[:12])


if __name__ == "__main__":
    main()
