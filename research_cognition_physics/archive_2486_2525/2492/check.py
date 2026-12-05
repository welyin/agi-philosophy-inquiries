"""Recompute the angular holdout from author data and verify the frozen derivative."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import struct
import zipfile
import zlib

import numpy as np


HERE = Path(__file__).resolve().parent
SETUPS = {
    "C": ("FigS5c_Ni110_2026.csv", 67206411, 525638, 0x69DBAA57,
          "60fed0987a8af0ba71dd9cefae17fb0daa98f1bbb376f0c2e110d9e71a942da5"),
    "D": ("FigS5d_Ni110_2026_5umMask.csv", 67732162, 542129, 0xCF4C3278,
          "62bb1117934051146734bb6f90a39fe352923ad9a127173fbf73e169d67cc14a"),
}
TEST_ANGLES = (0, 30, 60, 90)
W = np.array([0.5, -1., 1., -0.5])


def encode(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def read_member(source, spec):
    name, pos, length, crc, digest = spec
    if zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            raw = archive.read("Supplementary/" + name)
    else:
        # Official supplementary ZIP byte range 67206411..68274550 inclusive.
        packet = source.read_bytes()
        offset = pos - SETUPS["C"][1]
        header = struct.unpack_from("<4s5H3I2H", packet, offset)
        start = offset + 30
        assert header[0] == b"PK\x03\x04" and header[3] == 8
        assert packet[start:start + header[9]].decode() == "Supplementary/" + name
        start += header[9] + header[10]
        raw = zlib.decompress(packet[start:start + length], -15)
    assert zlib.crc32(raw) == crc and hashlib.sha256(raw).hexdigest() == digest
    return raw


def collect(source):
    out = {}
    for key, spec in SETUPS.items():
        raw = read_member(source, spec)
        table = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
        angle = list(map(int, table[0][1:]))
        numbers = np.array(table[1:], dtype=float)
        assert angle == list(range(91))
        speeds = numbers[:, 0]
        # Archive tabulated features, not a digitization. The four test columns
        # also retain every ordinate used to select their maxima offline.
        band = (speeds >= 2.0) & (speeds <= 3.3)
        s, intensity = speeds[band], numbers[band, 1:]
        assert len(s) > 400 and np.isfinite(intensity).all()
        peak = np.argmax(intensity, axis=0)
        out[key] = {
            "file": spec[0], "sha256_uncompressed": spec[-1],
            "speed_grid_selected": s.tolist(),
            "four_complete_selected_band_columns": {str(a): intensity[:, a].tolist() for a in TEST_ANGLES},
            "all_91_peak_row_indices_in_selected_band": peak.tolist(),
            "all_peaks_unique": bool(np.all(np.sum(intensity == intensity.max(axis=0), axis=0) == 1)),
            "table_dimensions_without_axis_labels": list(numbers[:, 1:].shape),
        }
    return {
        "archive": "https://zenodo.org/records/16875359/files/Supplementary.zip",
        "archive_md5_as_published": "dab3cbca20994fe92c006e731895abbd",
        "archive_size_bytes": 68510363, "csv_float_units": "um/ns = km/s",
        "archive_range_inclusive_used": [67206411, 68274550],
        "code_uses_data_release_member_names": True,
        "probe_task": "maximum tabulated ordinate in 2.0 through 3.3 km/s, all 91 measured angles 0 through 90 degrees",
        "provenance": "Curator Jakub Kusnir and collaborators, DOI 10.5281/zenodo.16875359, CC BY 4.0. Column C and D are separate optical configurations on the Ni(110) surface. Frequencies are author calibrated via the acoustic period.",
        "setups": out,
    }


def run(inp):
    peaks = {}
    results = {}
    for name, data in inp["setups"].items():
        grid = np.array(data["speed_grid_selected"])
        idx = np.array(data["all_91_peak_row_indices_in_selected_band"])
        assert data["all_peaks_unique"] and idx.shape == (91,)
        v = grid[idx]
        for a in TEST_ANGLES:
            spectrum = data["four_complete_selected_band_columns"][str(a)]
            assert np.argmax(spectrum) == idx[a]
        u = v[list(TEST_ANGLES)]
        r = float(W @ (u ** 2))
        # Sharp L-infinity change in the four speeds required for the exact
        # angular identity. The constant quadratic bias cancels since sum W=0.
        d = abs(r) / (2 * np.abs(W) @ u)
        adjusted = u - np.sign(r * W) * d
        assert np.min(adjusted) > 0 and abs(W @ (adjusted ** 2)) < 1e-12
        a, b, _, c = adjusted ** 2
        cross = (b - 0.75*a - 0.25*c) / (np.sqrt(3.)/2.)
        assert np.linalg.eigvalsh([[a,cross],[cross,c]])[0] > 0
        corrected_model = u[1] ** 2 + 0.5 * (u[3] ** 2 - u[0] ** 2)
        assert corrected_model > 0
        results[name] = {
            "peaks_at_0_30_60_90_km_s": u.tolist(),
            "heldout_scalar_metric_prediction_60_km_s": float(np.sqrt(corrected_model)),
            "heldout_actual_minus_predicted_km_s": float(u[2] - np.sqrt(corrected_model)),
            "identity_residual_km2_s2": r,
            "minimum_uniform_speed_change_to_fit_four_km_s": float(d),
            "absolute_residual_over_3_min_squared_speed_error": abs(r)/3,
            "mean_speed_all_angles_km_s": float(np.mean(v)),
            "band_edge_hits_out_of_91": int(np.sum((idx == 0) | (idx == len(grid)-1))),
            "grid_step_max_km_s": float(np.diff(grid).max()),
        }
        peaks[name] = v
    delta = peaks["D"] - peaks["C"]
    constant = np.full(91, peaks["C"].mean())
    re = np.sqrt(np.mean(delta**2))
    const_re = np.sqrt(np.mean((constant - peaks["D"])**2))
    results["cross_setup_holdout"] = {
        "mean_abs_km_s": float(np.mean(abs(delta))), "rms_km_s": float(re),
        "max_abs_km_s": float(abs(delta).max()),
        "max_abs_angles_deg": np.flatnonzero(np.isclose(abs(delta),abs(delta).max(),atol=1e-10,rtol=0)).tolist(),
        "constant_reference_fitted_on_C_rms_km_s": float(const_re),
        "rms_ratio_constant_over_angular_prediction": float(const_re/re),
        "independent_shot_confidence_interval": None,
    }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help="official Supplementary.zip or its stated range")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE / "inputs.json"
    i = collect(args.source) if args.source else json.loads(path.read_text(encoding="utf-8"))
    if args.source and args.write:
        path.write_bytes(encode(i))
    elif args.source:
        assert json.loads(path.read_text(encoding="utf-8")) == i
    obj = run(i)

    def rounded(x):
        if isinstance(x, dict):
            return {k: rounded(v) for k, v in x.items()}
        if isinstance(x, list):
            return [rounded(v) for v in x]
        return round(x, 11) if isinstance(x, float) else x

    blob = encode(rounded(obj))
    if args.write:
        (HERE / "results.json").write_bytes(blob)
    if args.check:
        assert (HERE / "results.json").read_bytes() == blob
    print(hashlib.sha256(blob).hexdigest()[:12])

