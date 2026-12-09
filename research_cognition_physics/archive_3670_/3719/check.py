"""Recompute the registered static-density transfer on Yao et al. source Fig3e."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def fit_transition(log_r, magnet, groups):
    # Every calibration control gets equal total weight; no held-out data enter.
    weight = np.array([1 / np.count_nonzero(groups == rank) for rank in groups])
    weight /= weight.sum()
    centers = np.linspace(log_r.min() - 2, log_r.max() + 2, 101)
    log_widths = np.linspace(-5, 3, 101)
    for _ in range(6):
        predictions = np.tanh((log_r[None, None, :] - centers[:, None, None])
                              / np.exp(log_widths)[None, :, None])
        loss = np.sum(weight * (predictions - magnet)**2, axis=-1)
        i, j = np.unravel_index(np.argmin(loss), loss.shape)
        assert 0 < i < len(centers) - 1 and 0 < j < len(log_widths) - 1
        center, width = centers[i], log_widths[j]
        dc, dw = centers[1] - centers[0], log_widths[1] - log_widths[0]
        centers = np.linspace(center - 2 * dc, center + 2 * dc, 31)
        log_widths = np.linspace(width - 2 * dw, width + 2 * dw, 31)
    return float(np.exp(center)), float(np.exp(width))


def sign_window(r, halfwidth, m):
    # For a deterministic sharp sign label, boundaries are open at nonzero readings.
    neg, pos = m < 0, m > 0
    return {
        "at_centers": [max(r[neg]), min(r[pos])],
        "if_each_density_can_be_chosen_in_its_box": [max((r - halfwidth)[neg]), min((r + halfwidth)[pos])],
        "if_every_density_in_every_box_must_work": [max((r + halfwidth)[neg]), min((r - halfwidth)[pos])],
    }


def robust_magnetization_inversion(r, dr, magnet, ranks):
    # A necessary ordinate error for any monotone response, even in one control.
    largest = (0.0, 0, 0)
    for i in range(len(r)):
        for j in range(len(r)):
            if ranks[i] == ranks[j] and r[i] + dr[i] < r[j] - dr[j]:
                largest = max(largest, ((magnet[i] - magnet[j]) / 2, i, j))
    bound, i, j = largest
    return {"required_common_halfwidth_in_M_at_least": bound,
            "low_density_source_row": i + 2, "high_density_source_row": j + 2,
            "density_ratio_boxes": [[r[i]-dr[i], r[i]+dr[i]], [r[j]-dr[j], r[j]+dr[j]]],
            "observed_M": [magnet[i], magnet[j]]}


def analyze(cfg):
    nc, n, m, dn = np.asarray(cfg["rows"], dtype=float).T
    assert min(nc) > 0 and min(n) > 0 and min(dn) > 0 and max(abs(m)) <= 1
    ranks = np.zeros(len(n), dtype=int)
    references = []
    for row in np.argsort(nc):
        if not references or not np.isclose(nc[row], references[-1], rtol=cfg["group_relative_tolerance"], atol=0):
            references.append(nc[row])
        ranks[row] = len(references)
    r, dr = n / nc, dn / nc
    train = ranks % 2 == 1
    theta, width = fit_transition(np.log(r[train]), m[train], ranks[train])
    prediction = np.tanh(np.log(r / theta) / width)
    correct = np.sign(r - 1) == np.sign(m)
    stable = (r - dr > 1) | (r + dr < 1)
    held = ~train
    delta = prediction[held] - m[held]
    biggest = np.flatnonzero(held)[np.argmax(abs(delta))]
    by_group = []
    for rank, nc_value in enumerate(references, 1):
        subset = ranks == rank
        by_group.append({"rank": rank, "nc_per_m3": nc_value, "count": int(sum(subset)),
                         "observed_r_range": [min(r[subset]), max(r[subset])],
                         "M_rms_error": float(np.sqrt(np.mean((prediction[subset] - m[subset])**2)))})
    by_row = []
    for i in range(len(n)):
        by_row.append({"row": i + 2, "rank": int(ranks[i]), "split": "fit" if train[i] else "hold",
                       "r": r[i], "dr": dr[i], "M_measured": m[i], "nominal_sign_hit": bool(correct[i]),
                       "density_stays_on_one_side": bool(stable[i]), "M_predicted": prediction[i]})
    return {
        "rows_total": len(n), "controls_total": len(references),
        "nominal_sign_correct": int(sum(correct)), "stable_rows": int(sum(stable)),
        "nominal_sign_correct_among_stable": int(sum(stable & correct)),
        "nominal_mismatch_source_rows": (np.flatnonzero(~correct) + 2).tolist(),
        "equal_control_training_groups": sorted(set(ranks[train].tolist())),
        "holdout_groups": sorted(set(ranks[held].tolist())),
        "training_rows": int(sum(train)), "holdout_rows": int(sum(held)),
        "theta": theta, "C": width, "equivalent_threshold_frequency_Hz_if_21p5_scale": theta * cfg["theory_epsilon_over_h_Hz"],
        "train_rowwise_M_RMSE": float(np.sqrt(np.mean((prediction[train] - m[train])**2))),
        "holdout_M_RMSE": float(np.sqrt(np.mean(delta**2))), "holdout_M_MAE": float(np.mean(abs(delta))),
        "holdout_sign_correct": int(sum(np.sign(prediction[held]) == np.sign(m[held]))),
        "holdout_max_abs_M_error": abs(prediction[biggest] - m[biggest]), "worst_source_row": int(biggest + 2),
        "sharp_threshold_windows": {"all": sign_window(r, dr, m), "train": sign_window(r[train], dr[train], m[train])},
        "exploratory_same_control_inversion": robust_magnetization_inversion(r, dr, m, ranks),
        "groups": by_group, "individual_rows": by_row,
    }


def check_contents(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key, value in actual.items():
            check_contents(value, saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for a, b in zip(actual, saved):
            check_contents(a, b)
    elif isinstance(actual, str):
        assert actual == saved
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=2e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source", type=Path, help="Optional original Fig. 3 XLSX; uses read-only openpyxl")
    args = parser.parse_args()
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    if args.source:
        import openpyxl
        assert hashlib.sha256(args.source.read_bytes()).hexdigest() == cfg["workbook"]["sha256"]
        workbook = openpyxl.load_workbook(args.source, read_only=True, data_only=True)
        source = list(workbook[cfg["workbook"]["sheet"]].values)
        assert list(source[0]) == cfg["workbook"]["columns"]
        np.testing.assert_array_equal(source[1:], cfg["rows"])
        workbook.close()
    output = analyze(cfg)
    path = HERE / "results.json"
    if args.check:
        check_contents(output, json.loads(path.read_text(encoding="utf-8")))
        print("PASS: registered Fig3e control split, signs, smoothing and interval certificates")
    else:
        path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in output.items() if k not in ("individual_rows", "groups")}, indent=2))
