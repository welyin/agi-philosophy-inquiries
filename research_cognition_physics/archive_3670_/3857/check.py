"""Cross-check the published experimental means and two theory workbooks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
HASHES = {
    "data_Figure_2.xlsx": "694f604714ef2263260ee414b9c9ef48",
    "data_Figure_3.xlsx": "e29aa8f256f535ffe823661fda97bfe9",
    "data_Extended_Data_Figure_S5.xlsx": "9a1f92fc6cd30d48dca9c92af86ff204",
    "data_Extended_Data_Figure_S7.xlsx": "74f3975ec0dc8768c875ab3f11123e10",
}
FIELDS = [0, 0.10, 0.22, 0.33, 0.45, 0.63]


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2) + "\n"


def load_source(folder):
    """Optional import of the original CC-BY workbooks. Normal checks use NumPy only."""
    from openpyxl import load_workbook

    books = {}
    hashes = {}
    for name, expected in HASHES.items():
        path = folder / name
        hashes[name] = hashlib.md5(path.read_bytes()).hexdigest()
        if expected and hashes[name] != expected:
            raise ValueError(f"Unexpected source digest: {name}")
        books[name] = load_workbook(path, read_only=True, data_only=True)

    def rows(name, sheet):
        return list(books[name][sheet].values)

    density = rows("data_Figure_2.xlsx", "Figure_2_a")
    string = rows("data_Figure_3.xlsx", "Figure_3_a")
    s5 = rows("data_Extended_Data_Figure_S5.xlsx", "Figure_S5_b")[2:]
    s7a = rows("data_Extended_Data_Figure_S7.xlsx", "Figure_S7_a")[2:]
    s7b = rows("data_Extended_Data_Figure_S7.xlsx", "Figure_S7_b")[3:]
    measurements = []
    for j, field in enumerate(FIELDS):
        first = 2 + 17 * j
        assert f"{field:.2f}".rstrip("0") in str(string[first-2][1]) or field == 0
        selected = slice(first, first + 13)
        assert [r[0] for r in string[selected]] == [r[0] for r in density[selected]]
        measurements.append({
            "chi_over_kappa": field,
            "gauge_string_rows_t_mean_sem": [list(r[:3]) for r in string[selected]],
            "measured_atom_populations_sites_1_to_10": [list(r[2:12]) for r in density[selected]],
        })
    # Retain the unmodified numerical rows bracketing every experimental time.
    # This also keeps the interpolation convention reproducible offline.
    source_times = np.array([r[0] for r in s5])
    target_times = [r[0] for r in string[2:15]]
    needed = set()
    for t in target_times:
        i = int(np.searchsorted(source_times, t))
        needed.update([max(0, i - 1), i])
    indices = sorted(needed)
    assert all(np.ptp([s5[i][0], s7a[i][0], s7b[i][0], s7b[i][5]]) < 3e-15 for i in indices)
    for book in books.values():
        book.close()
    return {
        "source": "Zhang et al., Nature Physics 21, 155–160 (2025)",
        "publication_doi": "10.1038/s41567-024-02702-x",
        "parent_record": "https://zenodo.org/records/13733573",
        "md5_original_xlsx": hashes,
        "time_convention": "Use the common printed source coordinate; no frequency conversion.",
        "ordered_chi_over_kappa": FIELDS,
        "ordered_disorder_over_kappa": [0, 0.10, 0.20, 0.24, 0.29],
        "source_rows": "Fig 2a C:L and Fig 3a A:C at Excel rows 3–15 +17 per field. S5b A:G, S7a A:F from Excel row 3. S7b A:C and F:H from Excel row 4. Indexed numerical rows below are the immediate neighbors of measured times.",
        "window_lower_inclusive": 2.4,
        "measurements": measurements,
        "theory_s5_t_six_clean_means": [list(s5[i][:7]) for i in indices],
        "theory_s7a_t_five_disorder_means_at_zero_field": [list(s7a[i][:6]) for i in indices],
        "theory_s7b_t_mean_sem_at_zero_then_mean_sem_at_0p10": [
            [s7b[i][j] for j in [0, 1, 2, 6, 7]] for i in indices],
    }


def as_list(values):
    return np.asarray(values).round(10).tolist()


def calculate(data):
    sample = data["measurements"]
    string_table = np.array([s["gauge_string_rows_t_mean_sem"] for s in sample])
    t = string_table[0, :, 0]
    assert np.all(string_table[:, :, 0] == t)
    mean, sem = string_table[:, :, 1], string_table[:, :, 2]
    n = np.array([s["measured_atom_populations_sites_1_to_10"] for s in sample])
    assert np.allclose(n.sum(axis=2), 10)
    conjugate_slope = 5 + (n[:, :, 1::2] - n[:, :, ::2]).sum(axis=2) / 2
    max_error = float(np.max(np.abs(conjugate_slope - mean)))
    assert max_error < 1e-12

    states = [i for i in range(2 ** 9) if not (i & (i << 1))]
    dipoles = (np.array(states)[:, None] >> np.arange(9)) & 1
    padded = np.pad(dipoles, ((0, 0), (1, 1)))
    populations = 1 + padded[:, 1:] - padded[:, :-1]
    vacuum = np.arange(9) % 2 == 0
    analytic = np.count_nonzero(dipoles != vacuum, axis=1)
    mechanical = 5 + (populations[:, 1::2] - populations[:, ::2]).sum(axis=1) / 2
    assert np.array_equal(analytic, mechanical)

    def interpolate(key):
        table = np.array(data[key])
        return np.array([np.interp(t, table[:, 0], col) for col in table[:, 1:].T])

    clean = interpolate("theory_s5_t_six_clean_means")
    scan = interpolate("theory_s7a_t_five_disorder_means_at_zero_field")
    disorder = interpolate("theory_s7b_t_mean_sem_at_zero_then_mean_sem_at_0p10")
    mask = t >= data["window_lower_inclusive"]
    late = mean[:, mask].mean(axis=1)
    width = sem[:, mask].mean(axis=1)
    clean_late = clean[:, mask].mean(axis=1)
    common_fraction = (late[0] - 1) / (clean_late[0] - 1)
    transfer = (clean_late - 1) / (clean_late[0] - 1)
    prediction = 1 + common_fraction * (clean_late - 1)
    # Triangle inequality, including shared calibration and arbitrary time covariance.
    residual_sd_upper = width + abs(transfer) * width[0]
    residual_sd_upper[0] = 0
    rmse = lambda residual: np.sqrt((residual ** 2).mean(axis=1))
    scan_rmse = rmse(scan - mean[0])
    best = int(np.argmin(scan_rmse))
    assert best == 3 and np.allclose(scan[best], disorder[0], rtol=0, atol=1e-12)
    dis_late = disorder[:, mask].mean(axis=1)
    contrast = late[0] - late[-1]
    return {
        "source_axis_t": as_list(t),
        "states_enumerated": len(states),
        "max_source_cross_read_residual": max_error,
        "chi_over_kappa": data["ordered_chi_over_kappa"],
        "mean_measured_in_late_window": as_list(late),
        "late_measurement_sd_upper_without_covariance": as_list(width),
        "late_difference_zero_minus_max_field": round(float(contrast), 10),
        "late_difference_sd_upper": round(float(width[0] + width[-1]), 10),
        "per_trace_t0_measured": as_list(mean[:, 0]),
        "clean_late_predictions": as_list(clean_late),
        "clean_rmse_all_13_times": as_list(rmse(clean - mean)),
        "zero_only_attenuation": round(float(common_fraction), 10),
        "all_late_predictions_using_zero_only_attenuation": as_list(prediction),
        "measured_minus_transferred": as_list(late - prediction),
        "transferred_residual_sd_upper_measurement_only": as_list(residual_sd_upper),
        "calibration_rmse_per_disorder": as_list(scan_rmse),
        "selected_d_over_kappa": data["ordered_disorder_over_kappa"][best],
        "rmse_selected_d_zero_and_heldout_0p1": as_list(rmse(disorder[[0, 2]] - mean[:2])),
        "selected_d_late_zero_and_heldout_0p1": as_list(dis_late[[0, 2]]),
        "selected_d_heldout_late_prediction_minus_measurement": round(float(dis_late[2] - late[1]), 10),
        "selected_d_heldout_sd_upper_measurement_plus_sim_table": round(float(dis_late[3] + width[1]), 10),
        "work_slope_reconstruction": "same batches; exact algebraic recoding conditional on the selected physical sector",
        "scope": "Grouped experimental means, not raw shots or an independently measured actuator work output.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--import-source", type=Path, metavar="XLSX_FOLDER")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source_path, out_path = HERE / "inputs.json", HERE / "results.json"
    if args.import_source:
        rebuilt = load_source(args.import_source)
        if args.write:
            source_path.write_text(dump(rebuilt), encoding="utf-8")
        else:
            assert rebuilt == json.loads(source_path.read_text(encoding="utf-8"))
    answer = calculate(json.loads(source_path.read_text(encoding="utf-8")))
    if args.write:
        out_path.write_text(dump(answer), encoding="utf-8")
    else:
        assert answer == json.loads(out_path.read_text(encoding="utf-8"))
    print("3857 verified: 89 configurations, 78 empirical cross-reads, five held-out fields")
