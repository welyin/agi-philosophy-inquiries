"""Finite constraint counting, an exact work witness, and Figure 4C replay."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def verify_sheet(path, expected_hash, data):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash
    namespace = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    parsed = {"full": [], "dilute": []}
    with ZipFile(path) as archive:
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        for row in sheet.findall(".//m:row", namespace):
            cells = {}
            for cell in row.findall("m:c", namespace):
                value = cell.findtext("m:v", None, namespace)
                if value is not None and cell.get("t", "n") == "n":
                    column = cell.get("r").rstrip("0123456789")
                    cells[column] = float(value)
            for name, columns in (("full", "ABC"), ("dilute", "EFG")):
                if all(c in cells for c in columns):
                    parsed[name].append([cells[c] for c in columns])
    assert parsed == data


def counts(n):
    z = [1, 1]
    for _ in range(2, n + 1):
        z.append(z[-1] + z[-2])
    return z


def moments(p, b):
    return [p * b**k + (b*b*(1-p)/2 if k == 4 else 0) for k in range(1, 5)]


def spectrum_test(n, b):
    z = counts(n)
    i = (n - 1) // 2
    p = z[i] * z[n-i-1] / z[-1]
    configs = [mask for mask in range(1 << (n - 1)) if not (mask & (mask << 1))]
    index = {mask: j for j, mask in enumerate(configs)}
    assert len(index) == z[-1]
    h = np.zeros((len(index), len(index)))
    num = []
    for row, mask in enumerate(configs):
        num.append(int(not ((mask | (mask << 1)) & (1 << i))))
        for edge in range(n-1):
            target = mask ^ (1 << edge)
            if target in index:
                h[row, index[target]] = 0.5
    e0, u0 = np.linalg.eigh(h)
    e1, u1 = np.linalg.eigh(h + b * np.diag(num))
    weights = np.abs(u1.T @ u0)**2 / len(index)
    work = e1[:, None] - e0[None, :]
    observed = [np.sum(weights * work**k) for k in range(1, 5)]
    assert np.allclose(observed, moments(p, b), atol=1e-12, rtol=0)
    assert abs(np.sum(weights * (work*(work-b))**2) - b*b*(1-p)/2) < 1e-12
    return len(index)


def run(cfg, data):
    n = cfg["matter_sites"]
    b = cfg["b"]
    z = counts(n)
    ps = [z[i]*z[n-i-1]/z[n] for i in range(n)]
    length = cfg["roi_count"]
    regions = [sum(ps[s:s+length])/length for s in range(n-length+1)]
    roi = regions[cfg["roi_first"]]
    point = ps[cfg["central_site_zero_index"]]
    comparison = {}
    for name, series in data.items():
        assert len(series) == 56 and [row[0] for row in series] == list(range(0, 112, 2))
        comparison[name] = {}
        for start in cfg["cutoffs_ms"]:
            tail = [row for row in series if row[0] >= start]
            mean = sum(row[1] for row in tail)/len(tail)
            width = sum(row[2] for row in tail)/len(tail)
            comparison[name][str(start)] = {
                "points": len(tail), "density": mean, "mean_minus_roi": mean-roi,
                "mean_tabulated_width": width, "inside_shift_by_one_width": abs(mean-roi) <= width,
                "quadrature_if_independent": math.sqrt(sum(row[2]**2 for row in tail))/len(tail)}
    return {"states": z[-1], "finite_full_mean": sum(ps)/n, "infinite_bulk": 1/math.sqrt(5),
            "central_25_mean": roi, "all_25_window_range": [min(regions), max(regions)],
            "center_density": point, "tpm_first_four": moments(point, b),
            "number_only_first_four": [point*b**k for k in range(1,5)],
            "tpm_witness": b*b*(1-point)/2, "number_only_witness": 0,
            "small_chain_dimensions_checked": [spectrum_test(k, b) for k in range(2, 9)],
            "observed_initial": {k: v[0][1] for k,v in data.items()}, "published_tails": comparison}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source-xlsx", type=Path)
    args = parser.parse_args()
    cfg = load("inputs.json")
    data = load(cfg["data"])
    if args.source_xlsx:
        verify_sheet(args.source_xlsx, cfg["source_sha256"], data)
    result = run(cfg, data)
    if args.check:
        assert result == load("results.json")
        print("3847 exact counts, spectrum and two observed series verified")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
