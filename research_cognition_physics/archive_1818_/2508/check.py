"""Thermal selection of frequency windows and independent RF readout on the same chip."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
SUBSET = HERE / "flux_traces.json.gz"


def extract(xlsx_paths):
    # openpyxl is only used when validating the source XLSX files once more.
    from openpyxl import load_workbook

    subset = {}
    for path, descriptor, key in zip(xlsx_paths, CONFIG["workbooks"], ("thermometer_v", "rf")):
        if hashlib.md5(path.read_bytes()).hexdigest() != descriptor["md5"]:
            raise ValueError(f"Wrong public source for {descriptor['name']}")
        book = load_workbook(path, read_only=True, data_only=True)
        sheet = book.active
        headings = list(next(sheet.iter_rows(min_row=2, max_row=2, values_only=True)))
        columns = [j for j in range(4, len(headings)) if isinstance(headings[j], (float,int))]
        flux = np.array([headings[j] for j in columns])
        requested = CONFIG["requested_flux_in_flux_quanta"]
        kept = [x for x in requested if flux[0] <= x <= flux[-1]]
        indices = [int(np.argmin(np.abs(flux - x))) for x in kept]
        assert len(indices) == len(set(indices)) == 4 and len(columns) == 44
        selected = [columns[i] for i in indices]
        rows = [row for row in sheet.iter_rows(min_row=4, values_only=True)
                if isinstance(row[1], (int,float))]
        frequency = [int(row[1]) for row in rows]
        requested_metadata = {"frequency_hz": frequency, "flux": flux[indices].tolist(),
                              "all_flux_min_max": [float(flux[0]),float(flux[-1])],
                              "selected_columns_one_based": [j+1 for j in selected]}
        if subset:
            assert all(subset[k] == v for k,v in requested_metadata.items())
        subset.update(requested_metadata)
        subset[key] = [[row[j] for j in selected] for row in rows]
        book.close()
    return (json.dumps(subset, separators=(",", ":"))+"\n").encode()


def evaluate(source):
    f = np.array(source["frequency_hz"])
    flux = np.array(source["flux"])
    thermal = np.array(source["thermometer_v"])
    rf = np.array(source["rf"])
    assert thermal.shape == rf.shape == (1051,4)
    assert np.all(np.diff(f) == 200000) and f[0] == 6930000000 and f[-1] == 7140000000
    assert np.all(rf > 0) and np.all(np.isfinite(thermal))
    test_rows = {}
    for n in [CONFIG["window_points"], *CONFIG["sensitivity_window_points"]]:
        weights = np.ones(n)/n
        rows = []
        for j in range(1,len(flux)):
            heat_shift = np.convolve(thermal[:,j]-thermal[:,0],weights,"valid")
            lo, hi = int(heat_shift.argmin()), int(heat_shift.argmax())
            assert abs(lo-hi) >= n
            heat_contrast = float(heat_shift[lo]-heat_shift[hi])
            log_rf_ratio = np.convolve(np.log(rf[:,j]/rf[:,0]),weights,"valid")
            rf_contrast = float(log_rf_ratio[lo]-log_rf_ratio[hi])
            rows.append({
                "flux":float(flux[j]),
                "selected_low_high_centers_Hz":[int(f[lo+n//2]),int(f[hi+n//2])],
                "four_cell_thermal_contrast_uV":round(heat_contrast*1e6,8),
                "log_RF_cross_ratio":round(rf_contrast,9),
                "RF_cross_ratio":round(np.exp(rf_contrast),9),
                "correlation_of_full_flux_contrasts":round(float(np.corrcoef(heat_shift,log_rf_ratio)[0,1]),8),
                "max_per_cell_thermometer_error_uV_preserving_selected_contrast_sign":round(abs(heat_contrast)*1e6/4,8),
                "max_per_cell_relative_RF_error_preserving_sign":round(float(np.tanh(abs(rf_contrast)/4)),9),
            })
        test_rows[str(n)] = rows
    return {"source_shapes_per_channel":[1051,44],"selected_columns_one_based":source["selected_columns_one_based"],
            "reference_flux":float(flux[0]),"all_flux_min_max":source["all_flux_min_max"],
            "unavailable_requested_flux":[0.5125,0.525],"grid_spacing_Hz":200000,
            "derived_window_results":test_rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--source",nargs=2,type=Path,metavar=("THERMAL_XLSX","RF_XLSX"))
    args = ap.parse_args()
    if args.source:
        original = extract(args.source)
        if SUBSET.exists():
            assert gzip.decompress(SUBSET.read_bytes()) == original
        elif not args.check:
            SUBSET.write_bytes(gzip.compress(original, mtime=0))
    raw = gzip.decompress(SUBSET.read_bytes())
    result = evaluate(json.loads(raw))
    result["selected_raw_values_sha256"] = hashlib.sha256(raw).hexdigest()
    payload = (json.dumps(result,indent=2)+"\n").encode()
    out = HERE / "results.json"
    if args.check:
        assert out.read_bytes() == payload
    else:
        out.write_bytes(payload)
    print("2508",hashlib.sha256(payload).hexdigest()[:12])
