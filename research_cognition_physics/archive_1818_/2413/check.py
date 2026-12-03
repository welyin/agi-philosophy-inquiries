"""Two independently labelled light-beam deflections with the original two heat receipts."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
O = np.zeros((2, 2))


def free(length):
    return np.block([[I, length * I], [O, I]])


def transverse_curvature(angle, k, a):
    co, si = math.cos(2 * angle), math.sin(2 * angle)
    return k * I + a * np.array([[co, si], [si, -co]])


def contact(curvature, width):
    if width == 0:
        return np.block([[I, O], [-curvature, I]])
    weights, axes = np.linalg.eigh(curvature / width)
    assert min(weights) > 0
    k = np.sqrt(weights)
    phase = k * width

    def in_frame(diagonal):
        return (axes * diagonal) @ axes.T

    c = in_frame(np.cos(phase))
    return np.block([[c, in_frame(np.sin(phase) / k)],
                     [in_frame(-np.sin(phase) * k), c]])


def optical_map(h, separation, curvature1, curvature2, width):
    # The same calibrated centers are kept for finite-width pulses.
    outer = free(h - width / 2)
    assembly = outer @ contact(curvature2, width) @ free(separation - width) @ contact(curvature1, width) @ outer
    image = assembly[:2, 2:]
    velocity = assembly[2:, 2:]
    twist_test = image.T @ velocity - velocity.T @ image
    assert np.linalg.norm(twist_test) < 1e-12
    return image


def heat_receipts(p, eta):
    law = {sign: F(0) for sign in (-1, 0, 1)}
    for material in (0, 1):
        for load in (0, 1):
            start = (p if material else 1-p) * (p if load else 1-p)
            for swapped, weight in [(True, eta), (False, 1-eta)]:
                final = material if swapped else load
                final_material = load if swapped else material
                assert final + final_material == material + load
                law[final-load] += start * weight
    return law


def rounded(value):
    return round(float(value), 11) or 0.0


def study(cfg, width):
    h, length = cfg["h"], cfg["separation"]
    k, a = cfg["trace_half_each"], cfg["shear_each"]
    first = transverse_curvature(0, k[0], a[0])
    rows = {}
    for angle in cfg["angles_degrees"]:
        second = transverse_curvature(math.radians(angle), k[1], a[1])
        d = optical_map(h, length, first, second, width)
        reverse = optical_map(h, length, second, first, width)
        assert np.allclose(d.T, reverse, rtol=0, atol=1e-12)
        if width == 0:
            prediction = ((2*h+length)*I - h*(h+length)*(first+second) + h*h*length*second@first)
            assert np.allclose(prediction, d, rtol=0, atol=1e-12)
        rows[angle] = (np.linalg.det(d), d[1,0] - d[0,1], d)
    area_jump = rows[90][0] - rows[0][0]
    residue = rows[45][1] - length/(2*h*h) * area_jump
    aligned = np.diag(rows[0][2])
    crossed = np.diag(rows[90][2])
    for angle, (area, _, measured) in rows.items():
        co, si = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        expected = np.array([
            [co*co*aligned[0]+si*si*crossed[0], co*si*(crossed[1]-aligned[1])],
            [co*si*(aligned[0]-crossed[0]), co*co*aligned[1]+si*si*crossed[1]],
        ])
        assert np.linalg.norm(expected-measured) < 1e-12
        assert abs(area-co*co*rows[0][0]-si*si*rows[90][0]) < 1e-12
    assert abs(rows[45][0]-rows[-45][0]) < 1e-12
    assert abs(rows[45][1]+rows[-45][1]) < 1e-12
    if width == 0:
        assert abs(area_jump-4*h**4*a[0]*a[1]) < 1e-12
        assert abs(residue) < 1e-12
    return rows, {
        "orientations": {str(angle): {"area_per_solid_angle": rounded(area),
            "signed_difference": rounded(odd),
            "map": [[rounded(v) for v in line] for line in matrix]} for angle,(area,odd,matrix) in rows.items()},
        "crossed_minus_aligned_area": rounded(area_jump),
        "signed_45_minus_thin_prediction": rounded(residue),
        "finite_width_signed_45_from_0_and_90_trace": rounded((sum(aligned)-sum(crossed)) / 2),
        "finite_width_area_45_from_two_calibration_areas": rounded((rows[90][0]+rows[0][0]) / 2),
        "matched_receipt_moment_from_signed_45": rounded(3*rows[45][1] / 16),
    }


def joint_distribution(heat, rows, linked):
    probabilities = {}
    for q, p in heat.items():
        for q2, p2 in heat.items():
            driver = q if linked else q2
            s = rounded(rows[45*driver][1])
            record = (q, q2, s)
            probabilities[record] = probabilities.get(record, F(0)) + p*p2
    return probabilities


def marginal(distribution, key):
    result = {}
    for row,p in distribution.items():
        value = key(row)
        result[value] = result.get(value, F(0)) + p
    return result


def run():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    old = json.loads((HERE.parent/"2410"/"inputs.json").read_text(encoding="utf-8"))
    assert old["all_birth_pairs_including_load_purifications"] == cfg["ancestor_pairs_already_registered"]
    assert old["contact_exchange_probability"] == cfg["exchange_probability"]
    assert old["moving_member_excitation_probability"] == old["load_excitation_probability"] == cfg["p_thermal"]
    assert cfg["daughters"] <= old["ready_pairs"] and cfg["additional_load_marginals"] <= old["honest_thermal_loads_reserved"]
    heat = heat_receipts(F(cfg["p_thermal"]), F(cfg["exchange_probability"]))
    rows, baseline = study(cfg, 0)
    linked, replacement = [joint_distribution(heat, rows, choice) for choice in (True,False)]
    for key in [lambda row: row[:2], lambda row: row[2]]:
        assert marginal(linked,key) == marginal(replacement,key)
    products = [sum(float(p)*row[0]*row[2] for row,p in table.items()) for table in (linked, replacement)]
    assert abs(products[1]) < 1e-15 and products[0] > 0
    finite = {str(w): study(cfg,w)[1] for w in cfg["regular_widths"]}
    return {"heat_quanta_probabilities": {str(q): str(p) for q,p in heat.items()},
            "thin": baseline, "finite_width_exact_constant_tidal_layers": finite,
            "mean_original_receipt_times_signed_image": [rounded(x) for x in products],
            "optical_polar_rotation_deg_at_45": rounded(math.degrees(math.atan2(rows[45][1], np.trace(rows[45][2])))),
            "length_units_in_area_and_signed_difference": [2,1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(run(), indent=2, allow_nan=False) + "\n").encode()
    target = HERE/"results.json"
    if args.check or target.exists():
        if payload != target.read_bytes():
            raise SystemExit("results differ")
    else:
        with target.open("xb") as output:
            output.write(payload)
    print("2413 main", hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
