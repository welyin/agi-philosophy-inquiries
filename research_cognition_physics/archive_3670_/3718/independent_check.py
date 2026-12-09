"""Independent hold-period curvature and impulse test for Fig. 4c."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import posixpath
from xml.etree import ElementTree as ET
import zipfile

import numpy as np


HERE = Path(__file__).resolve().parent


def verify_archive(path, cfg):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == cfg["workbook"]["sha256"]
    main = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    with zipfile.ZipFile(path) as archive:
        sheets = ET.fromstring(archive.read("xl/workbook.xml")).find(f"{main}sheets")
        sheet_id = next(item.attrib[rel] for item in sheets if item.attrib["name"] == "Fig4c")
        targets = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        target = next(item.attrib["Target"] for item in targets if item.attrib["Id"] == sheet_id)
        dataset = target.lstrip("/") if target.startswith("/") else posixpath.join("xl", target)
        xml = ET.fromstring(archive.read(dataset))
        nums = {cell.attrib["r"]: float(cell.findtext(f"{main}v"))
                for cell in xml.iter(f"{main}c") if cell.attrib.get("t", "n") == "n" and cell.find(f"{main}v") is not None}
    rows = [[nums.get(f"{column}{row}") for column in "ABCDEFGHI"] for row in range(2, 9)]
    np.testing.assert_allclose(np.array(rows, dtype=float), np.array(cfg["rows"]["Fig4c"], dtype=float), equal_nan=True)


def hold_test(t, y, sigma):
    k_best, max_acc = 0.0, 0.0
    worst_times = []
    for i, j, k in combinations(range(len(t)), 3):
        left_weight = (t[k] - t[j]) / (t[k] - t[i])
        right_weight = 1 - left_weight
        departure = abs(y[j] - left_weight * y[i] - right_weight * y[k])
        total_width = sigma[j] + left_weight * sigma[i] + right_weight * sigma[k]
        factor = departure / total_width
        if factor > k_best:
            k_best, worst_times = factor, np.rint(1000 * t[[i, j, k]]).astype(int).tolist()
        curvature = 2 * max(0, departure - total_width) / ((t[j] - t[i]) * (t[k] - t[j]))
        max_acc = max(max_acc, curvature / 1000)
    # Direct slope bounds for an affine curve through all scaled intervals.
    slopes_lower, slopes_upper = [], []
    for i, j in combinations(range(len(t)), 2):
        width = k_best * (sigma[i] + sigma[j])
        slopes_lower.append((y[j] - y[i] - width) / (t[j] - t[i]))
        slopes_upper.append((y[j] - y[i] + width) / (t[j] - t[i]))
    assert max(slopes_lower) <= min(slopes_upper) + 1e-9
    return {"minimum_interval_multiplier_for_line": k_best, "worst_three_times_ms": worst_times,
            "required_peak_abs_accel_mm_s2_in_one_width_boxes": max_acc}


def evaluate(cfg):
    data = np.array(cfg["rows"]["Fig4c"], dtype=float)
    t = data[:, 0] / 1000
    step = t[1] - t[0]
    np.testing.assert_allclose(np.diff(t), step)
    assert t[2] * 1000 == cfg["controls"]["ramp_ms"]
    result = {}
    for color, col in [("magenta", 1), ("red", 3), ("blue", 5)]:
        y, s = data[:, col], data[:, col+1]
        result[color] = hold_test(t[2:], y[2:], s[2:])
        # Differentiate the ramp quadratic exactly at the switch, before using hold data.
        w_end = np.array([1, -4, 3, 0, 0, 0, 0]) / (2 * step)
        w_late = np.array([0, 0, -1, 0, 0, 0, 1]) / (t[-1] - t[2])
        w = w_end - w_late
        result[color].update({
            "ramp_terminal_velocity_um_s": w_end @ y,
            "hold_endpoint_velocity_um_s": w_late @ y,
            "difference_initial_minus_hold_um_s": w @ y,
            "difference_max_change_with_one_width_boxes_um_s": abs(w) @ s,
        })
    for color in ("red", "blue"):
        start = cfg["controls"]["initial_a0"]
        end = cfg["controls"]["final_a0"][color]
        result[color]["impulse_relative_bounds_independent_20percent_density"] = [
            (0.8 * end - 1.2 * start) / (end - start),
            (1.2 * end - 0.8 * start) / (end - start),
        ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Optional unmodified publisher Fig. 4 workbook")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    if args.source:
        verify_archive(args.source, cfg)
    output = evaluate(cfg)
    target = HERE / "independent_results.json"
    if args.check:
        expected = json.loads(target.read_text(encoding="utf-8"))
        assert output.keys() == expected.keys()
        for color, items in output.items():
            assert items.keys() == expected[color].keys()
            for key, value in items.items():
                np.testing.assert_allclose(value, expected[color][key], rtol=1e-10, atol=1e-10)
        print("PASS: independent post-ramp interval and velocity tests")
    else:
        target.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(output, indent=2))
