"""Two composition coordinates, two Earth torsion rows and two external holdouts."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
UNIT = 1e-13


def logratio(eta):
    return 2 * np.arctanh(np.asarray(eta) * UNIT / 2) / UNIT


def eta_from_log(z):
    return 2 * np.tanh(np.asarray(z) * UNIT / 2) / UNIT


def matrix(pos):
    return pos[0] - pos[1:]


def weights(mat, target):
    return np.linalg.solve(mat.T, target)


def atoms(data, m1=None, m2=None):
    m1 = data["mass85_u"] if m1 is None else m1
    m2 = data["mass87_u"] if m2 is None else m2
    return np.array([85 / m1 - 87 / m2, data["atomic_number"] * (1 / m1 - 1 / m2)])


def corners(lows, highs):
    return list(itertools.product(*zip(lows, highs)))


def projections(w, y, width):
    center = float(w @ logratio(y))
    extreme = [float(eta_from_log(w @ logratio(v))) for v in corners(y - width, y + width)]
    x = abs(w) * width
    return {"weights": list(w), "predicted_eta": float(eta_from_log(center)), "one_width_box": [min(extreme), max(extreme)],
            "sigma_if_rho_zero": float(np.linalg.norm(x)), "sigma_range_for_any_rho": [abs(x[0] - x[1]), x.sum()]}


def slice_bounds(w, usable_box, sat, target):
    # Vertices of an axis-aligned rectangle intersected with a narrow strip.
    lo, hi = usable_box
    candidates = list(corners(lo, hi))
    for boundary in sat:
        for fixed in (0, 1):
            other = 1 - fixed
            for endpoint in (lo[fixed], hi[fixed]):
                row = np.zeros(2)
                row[fixed] = endpoint
                row[other] = (boundary - w[fixed] * endpoint) / w[other]
                candidates.append(row)
    valid = [np.array(v) for v in candidates if np.all(v >= lo - 1e-11) and np.all(v <= hi + 1e-11)
             and sat[0] - 1e-11 <= w @ v <= sat[1] + 1e-11]
    assert len(valid) >= 3
    p = [float(eta_from_log(target @ v)) for v in valid]
    return [min(p), max(p)]


def coefficient_table(data, first, second):
    return np.array([[data[key][first], data[key][second]] for key in ("Be", "Ti", "Al")])


def rounded_boxes(coords, cfg, y, width):
    # Separate multiaffinity of Cramer's determinants and common-sign
    # denominator make the extrema of their ratios attainable at vertices.
    eps = cfg["torsion"]["rounded_composition_width"]
    r, s = cfg["rubidium"], cfg["satellite"]
    wa = s["table_pair_round_width"]
    sat_center = np.array(s["delta_B_Z_fayet_table_II"])
    iso = [atoms(r, a, b) for a in [r["mass85_u"] - r["mass85_width"], r["mass85_u"] + r["mass85_width"]]
           for b in [r["mass87_u"] - r["mass87_width"], r["mass87_u"] + r["mass87_width"]]]
    sats = list(corners(sat_center - wa, sat_center + wa))
    ybox = np.asarray(corners(y - width, y + width))
    bounds = {"Rb": [], "alloys": []}
    nominal_weights = {"Rb": weights(matrix(coords), atoms(r)),
                       "alloys": weights(matrix(coords), sat_center)}
    weight_motion = {k: np.zeros(2) for k in bounds}
    dets = []
    for choices in itertools.product((-eps, eps), repeat=6):
        m = matrix(coords + np.array(choices).reshape(3, 2))
        dets.append(np.linalg.det(m))
        for tgt_set, label in ((iso, "Rb"), (sats, "alloys")):
            for target in tgt_set:
                w = weights(m, target)
                bounds[label].extend(list(eta_from_log(logratio(ybox) @ w)))
                weight_motion[label] = np.maximum(weight_motion[label], abs(w - nominal_weights[label]))
    assert min(dets) > 0
    # Outer bound for the conditioned interval: expand the satellite strip
    # by the greatest possible coefficient error over all allowed y, then
    # expand the nominal Rb projection by its own composition uncertainty.
    max_y = np.max(abs(logratio(ybox)), axis=0)
    sat_pad = weight_motion["alloys"] @ max_y
    rb_pad = weight_motion["Rb"] @ max_y
    hw = s["stat"] + s["sys"]
    center = s["eta_Ti_alloy_minus_Pt_alloy"]
    sat_strip = logratio([center - hw, center + hw]) + np.array([-sat_pad, sat_pad])
    cond = slice_bounds(nominal_weights["alloys"], [logratio(y - width), logratio(y + width)], sat_strip, nominal_weights["Rb"])
    cond = eta_from_log(logratio(cond) + np.array([-rb_pad, rb_pad]))
    return {k: [min(v), max(v)] for k, v in bounds.items()} | {"training_determinant_box": [min(dets), max(dets)],
            "conditioned_Rb_conservative_outer_box": list(cond)}


def calc(cfg):
    torsion = cfg["torsion"]
    table = torsion["table1"]
    trows = list(torsion["table3"].values())
    y = np.array([r["eta"] for r in trows])
    sigma = np.array([r["width"] for r in trows])
    c = coefficient_table(table, "B", "Z")
    m = matrix(c)
    rv = atoms(cfg["rubidium"])
    sv = np.array(cfg["satellite"]["delta_B_Z_fayet_table_II"])
    center = np.linalg.solve(m, logratio(y))
    inv = np.linalg.inv(m)
    intervals = []
    for vertex in corners(y - sigma, y + sigma):
        intervals.append(np.linalg.solve(m, logratio(vertex)))
    intervals = np.asarray(intervals)
    r = projections(weights(m, rv), y, sigma)
    s = projections(weights(m, sv), y, sigma)
    actual = cfg["satellite"]
    satbox = logratio(np.array([actual["eta_Ti_alloy_minus_Pt_alloy"] - actual["stat"] - actual["sys"],
                                actual["eta_Ti_alloy_minus_Pt_alloy"] + actual["stat"] + actual["sys"]]))
    conditioned = slice_bounds(np.array(s["weights"]), [logratio(y-sigma), logratio(y+sigma)], satbox, np.array(r["weights"]))
    p_zn = matrix(coefficient_table(table, "N", "Z"))
    rq_nz = [rv[0] - rv[1], rv[1]]
    no_ti = np.array([m[0, 1], -m[0, 0]]) / np.linalg.norm(m[0])
    assert abs(m[0] @ no_ti) < 1e-15 and abs(rv @ no_ti) > 1e-3
    return {"coordinates_B_Z": {"M": m.tolist(), "det": float(np.linalg.det(m)), "condition_number": np.linalg.cond(m),
                "coefficients_in_1e-13": list(center), "coefficient_boxes": [intervals.min(axis=0).tolist(), intervals.max(axis=0).tolist()],
                "coefficient_sigmas_rho_zero": list(np.linalg.norm(inv * sigma, axis=1)),
                "single_row_null_direction": no_ti.tolist(), "Rb_projection_on_null": float(rv @ no_ti)},
            "Rb_85_minus_87": {"delta_B_Z": rv.tolist(), **r},
            "orbital_Ti_minus_Pt": {"delta_B_Z": sv.tolist(), **s},
            "conditional_Rb_after_orbital_box_using_printed_central_compositions": conditioned,
            "Rb_box_reduction_factor_central_compositions": (r["one_width_box"][1] - r["one_width_box"][0]) / (conditioned[1] - conditioned[0]),
            "rounding_and_training_width_boxes": rounded_boxes(c, cfg, y, sigma),
            "alternative_rounded_N_Z_column_Rb": projections(weights(p_zn, rq_nz), y, sigma),
            "Rb_measured_minus_predicted": cfg["rubidium"]["eta_85_minus_87"] - r["predicted_eta"],
            "satellite_measured_minus_predicted": actual["eta_Ti_alloy_minus_Pt_alloy"] - s["predicted_eta"]}


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for i, j in zip(a, b):
            compare(i, j)
    else:
        assert math.isclose(a, b, rel_tol=2e-9, abs_tol=1e-11), (a, b)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = cli.parse_args()
    res = calc(json.loads((BASE / "inputs.json").read_bytes()))
    out = BASE / "results.json"
    if args.write:
        out.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        compare(res, json.loads(out.read_bytes()))
        print("2950 two-component Earth-source calibration, isotope/alloy holdouts and bounds verified")

