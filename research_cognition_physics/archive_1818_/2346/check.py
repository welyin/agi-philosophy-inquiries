"""Checks using the three immutable Zheng et al. processed data files."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_tables(settings):
    tables = {}
    for name, expected in settings["md5"].items():
        contents = (HERE / name).read_bytes()
        if hashlib.md5(contents).hexdigest() != expected:
            raise ValueError(f"Source MD5 mismatch in {name}")
        rows = list(csv.reader(contents.decode("utf-8-sig").splitlines()))
        tables[name] = np.array([[float(value) if value else np.nan
                                  for value in row] for row in rows[2:]])
    assert [table.shape for table in tables.values()] == [(10, 17), (14, 6), (1, 20)]
    return tables


def density_settings(table, settings):
    count, count_se, detuning, detuning_se = table[:4, :4].T
    # Both extremes bracket the remaining two conditions. Use equal provenance
    # for count and detuning error; the rectangle does not assert joint coverage.
    lo, hi = 0, -1
    slope = (detuning[hi] - detuning[lo]) / (count[hi] - count[lo])
    prediction = detuning[lo] + slope * (count[1:3] - count[lo])
    corner_slopes = []
    for s, t, u, v in itertools.product((-1, 1), repeat=4):
        dy = (detuning[hi] + s * detuning_se[hi]) - (detuning[lo] + t * detuning_se[lo])
        dx = (count[hi] + u * count_se[hi]) - (count[lo] + v * count_se[lo])
        corner_slopes.append(dy / dx)
    # Detunings are 1e-18, provide response in 1e-19 per 100 atoms.
    scale = 1000
    W = 1 / detuning_se
    design = np.column_stack((count, np.ones_like(count)))
    fit = np.linalg.lstsq(design * W[:, None], detuning * W, rcond=None)[0]
    target = settings["height_symmetric_pair_cm"] * settings["expected_redshift_1e19_per_cm"]
    counts = [target / (10 * s) for s in corner_slopes]
    return {
        "outer_secant_1e19_per_100_atoms": slope * scale,
        "one_reported_error_box_secant_interval": [min(corner_slopes)*scale, max(corner_slopes)*scale],
        "inner_observed_minus_predicted_1e18": (detuning[1:3] - prediction).tolist(),
        "all_four_y_weighted_affine_slope_1e19_per_100": fit[0] * scale,
        "normal_redshift_at_this_pair_1e19": target,
        "equivalent_count_imbalance_nominal": target / (10 * slope),
        "equivalent_count_imbalance_in_outer_boxes": [min(counts), max(counts)]
    }


def lattice_projections(table):
    height, depth = table[:, 14], table[:, 10]
    light_depth, light_height, errors = table[:, 12], table[:, 15], table[:, 16]
    np.testing.assert_array_equal(table[:, 13], errors)
    design = np.column_stack((height, depth))
    nearby = height == 0.25
    assert np.count_nonzero(nearby) == 4
    change = light_depth - light_height
    coeffs = np.linalg.lstsq(design[nearby], change[nearby], rcond=None)[0]
    difference = change - design @ coeffs
    assert np.max(abs(difference)) < 2e-13
    weighted_slope = np.sum(height*light_height/errors**2) / np.sum((height/errors)**2)
    return {
        "short_pair_fitted_height_and_depth_coefficients_in_csv_units": coeffs.tolist(),
        "held_six_edges_max_residual_lt_csv_units": 2e-13,
        "pair_errors_d_e_identical": True,
        "through_zero_e_diagonal_weighted_slope_in_csv_units_per_cm": weighted_slope
    }


def summary(samples, errors):
    weights = errors**-2
    return np.average(samples, weights=weights), 1 / np.sqrt(sum(weights))


def runs(table, settings):
    ids, slopes, errs = table[:, 3:].T
    np.testing.assert_array_equal(ids, range(1, 15))
    split = settings["run_split_after"]
    first, first_se = summary(slopes[:split], errs[:split])
    last, last_se = summary(slopes[split:], errs[split:])
    all_mean, all_se = summary(slopes, errs)
    residual_chi_sq = sum(((slopes - all_mean)/errs)**2)
    sem = math.hypot(first_se, last_se)
    return {
        "first_and_second_means_1e19_per_cm": [first, last],
        "conditional_statistical_se_by_block": [first_se, last_se],
        "second_minus_first": last - first,
        "conditional_difference_se": sem,
        "conditional_difference_standardized": (last - first)/sem,
        "all_mean": all_mean,
        "reduced_chi_square": residual_chi_sq/(len(slopes)-1),
        "scaled_overall_se": all_se * math.sqrt(residual_chi_sq/(len(slopes)-1))
    }


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(x) for key, x in value.items()}
    if isinstance(value, list):
        return [rounded(x) for x in value]
    if isinstance(value, float) and abs(value) >= 1e-9:
        return round(value, 10)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    settings = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    tables = load_tables(settings)
    result = {
        "round": 2346,
        "verified_source_md5": settings["md5"],
        "density": density_settings(tables["Fig2.csv"], settings),
        "light_shift_projections": lattice_projections(tables["Fig2.csv"]),
        "run_consistency": runs(tables["Fig3.csv"], settings),
        "new_unmodelled_gravitational_source_measurement": None
    }
    payload = (json.dumps(rounded(result), indent=2, allow_nan=False) + "\n").encode()
    path = HERE / "results.json"
    if args.check:
        if path.read_bytes() != payload:
            raise SystemExit("2346 replay mismatch")
    else:
        with path.open("xb") as stream:
            stream.write(payload)
    print("2346", hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
