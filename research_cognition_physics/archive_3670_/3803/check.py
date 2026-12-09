"""Finite count discriminator for the Wang crossed-control experiment."""
import argparse
import hashlib
import importlib.util
import io
import itertools
import json
import math
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET

import numpy as np


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "3802"


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def audit_archive(cfg, archive, publisher_archives):
    previous = load(PREVIOUS / "inputs.json")
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == previous["zip_sha"]
    importer = importlib.util.spec_from_file_location("round3802", PREVIOUS / "check.py")
    checked = importlib.util.module_from_spec(importer)
    importer.loader.exec_module(checked)
    assert checked.extract(previous, archive) == load(PREVIOUS / "source_tables.json")
    with zipfile.ZipFile(archive) as z:
        sheets = [name for name in z.namelist()
                  if name.startswith("zenodo/") and "/data/" in name and name.endswith(".xlsx")]
        assert len(sheets) == 8
        for name in sheets:
            with zipfile.ZipFile(io.BytesIO(z.read(name))) as book:
                wb = ET.fromstring(book.read("xl/workbook.xml"))
                assert len(wb.findall(".//{*}sheet")) == 1
            rows = checked.workbook(z.read(name))
            assert len({"tcw", "saw"} & rows[0].keys()) == 1
        for name, axes in [("coulomb_peaks", ("V_P=", "SAW power=")),
                           ("coulomb_diamonds", ("V_P=", "V_b="))]:
            header = z.read(f"zenodo/sfig1/data/{name}.txt").splitlines()[0].decode()
            assert all(axis in header for axis in axes)
        cut = np.loadtxt(io.BytesIO(z.read(cfg["raw_cut"])), delimiter=",")
        np.testing.assert_allclose(cut, cfg["raw_cut_rows"], rtol=0, atol=1e-11)
        for number,path in publisher_archives:
            if path is None:
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest == cfg["publisher_files"][f"MOESM{number}_ESM.zip"]
            with zipfile.ZipFile(path) as pub:
                base = f"sfig{number}/data/"
                shared = 0
                for name in pub.namelist():
                    if not name.startswith(base) or name.endswith("/") or "/." in name:
                        continue
                    if name.endswith(" - Copy.xlsx"):
                        fewer = checked.workbook(pub.read(name))
                        more = checked.workbook(pub.read(name.replace(" - Copy","")))
                        assert len(fewer)==len(more)==3
                        for x,y in zip(fewer,more):
                            assert x["barrier(V)"]==y["tcw"] and x["delta(mV)"]==y["epsilon"]
                        continue
                    assert pub.read(name)==z.read("zenodo/"+name)
                    shared += 1
                assert shared == {4:16,6:6}[number]


def single_response(data, key, setting):
    pars = {source: (width, midpoint) for source, value, width, midpoint, _ in data[key]
            if abs(value - setting) < 1e-8}
    return pars["lower"], pars["upper"]


def gate(x, fit):
    width, center = fit
    return 1 / (1 + np.exp((x - center) / width))


def split(a, c, b):
    denom = a * (1-b) + c * b
    return c * (b + a - 2*a*b) / denom


def split_interval(x, d, fit, mx, ep):
    sources = (fit[0], fit[0], fit[1])
    windows = []
    for shift, source in zip((d, -d, d), sources):
        lower = np.maximum(0, gate(x + shift + mx, source) - ep)
        upper = np.minimum(1, gate(x + shift - mx, source) + ep)
        windows.append((lower, upper))
    values = [split(a, c, b) for a, c, b in itertools.product(*windows)]
    return np.min(values, axis=0), np.max(values, axis=0)


def bounds(x, ds, fit, mx, ep):
    low, high = (split_interval(x, d, fit, mx, ep) for d in ds)
    return low, high, high[0] - low[1]


def run(cfg, tables):
    b, p, pref = (cfg[k] for k in ("barrier_V", "power_dBm", "reference_power_dBm"))
    fits = {"barrier_cut": single_response(tables, "bar_single", b),
            "power_cut": single_response(tables, "rf_single", p)}
    radio = {round(x, 8): (d, err) for x, d, err in tables["rf_delta_curves"]}
    dbar, ebar = next((d, err) for x, d, err, *_ in tables["bar_delta"] if abs(x-b) < 1e-8)
    d0 = dbar + radio[p][0] - radio[pref][0]
    ds = [d0 - cfg["fork_mV"], d0]
    width = cfg["voltage_halfwidth_mV"]
    sum_fit_width = ebar + radio[p][1] + radio[pref][1]
    m = 12
    ep = math.sqrt(math.log(2*m/cfg["cal_error_probability"])/(2*cfg["single_shots_per_setting"]))
    ep += cfg["single_systematic"]
    pair_radius = math.sqrt(math.log(2/cfg["pair_error_probability"])/(2*cfg["pair_shots"]))
    system = cfg["pair_systematic"]
    start, stop, step = cfg["gate_candidates_mV"]
    grid = np.arange(start, stop+step/2, step)
    raw_margin = np.minimum.reduce([bounds(grid, ds, fit, width, ep)[2] for fit in fits.values()])
    chosen = float(grid[np.argmax(raw_margin)])
    out = {}
    for label, fit in fits.items():
        nom = [float(split(gate(chosen+d, fit[0]), gate(chosen-d, fit[0]),
                           gate(chosen+d, fit[1]))) for d in ds]
        low, high, gap = bounds(chosen, ds, fit, width, ep)
        odds_change = (ds[1]-ds[0])*(1/fit[0][0] - 1/fit[1][0])
        item = {"nominal_P11": nom, "low_interval": low, "high_interval": high,
                "gap_before_pair_readout": gap, "log_P20_over_P02_change": odds_change,
                "conditional_same_rail_fraction_difference_ceiling": np.tanh(abs(odds_change)/4),
                "spectator_shift_halfwidth_mV": {}}
        for extra in [*cfg["weakening_extra_mV"], sum_fit_width]:
            _, _, g = bounds(chosen, ds, fit, width+extra, ep)
            item["spectator_shift_halfwidth_mV"][f"{extra:.6f}"] = float(g)
        threshold = (high[0]+low[1])/2
        item["higher_if_Nsplit_at_least"] = math.ceil(threshold*cfg["pair_shots"])
        item["model_error_max_given_statistics"] = gap/2-system-pair_radius
        budgets = []
        for eta in cfg["model_error_levels"]:
            slack = gap/2-system-eta
            n = math.floor(math.log(2/cfg["pair_error_probability"])/(2*slack**2))+1 if slack>0 else None
            budgets.append({"eta": eta, "sufficient_Npair": n})
        item["pair_resource_by_model_error"] = budgets
        out[label] = item
    gate_d = {v: d for v, d, *_ in tables["bar_delta"]}
    t0,t1 = cfg["barrier_validation_train_V"]
    d_test = gate_d[t0] + (b-t0)*(gate_d[t1]-gate_d[t0])/(t1-t0)
    tests = []
    for raw in cfg["raw_cut_rows"]:
        x, pll, p11, puu, err = raw
        x_mV = x*1000
        lower, upper = fits["barrier_cut"]
        forecast = 100*split(gate(x_mV+d_test, lower), gate(x_mV-d_test, lower),
                             gate(x_mV+d_test, upper))
        tests.append({"detuning_mV": x_mV, "split_pct": p11, "cross_gate_forecast_pct":forecast,
                      "unclassified_pct": 100-pll-p11-puu, "reported_error_pct": err})
    residuals = np.array([row["cross_gate_forecast_pct"]-row["split_pct"] for row in tests])
    existing = {"d_forecast_mV":d_test,"n":len(tests),"rms_pp":np.sqrt(np.mean(residuals**2)),
                "max_abs_pp":max(abs(residuals)), "mean_signed_pp":residuals.mean(),
                "nearest_to_design":min(tests,key=lambda row:abs(row["detuning_mV"]-chosen))}
    return {"two_shifts_mV": ds, "gated_detuning_mV": chosen, "single_inputs": fits,
            "shift_one_width_sum_mV": sum_fit_width, "individual_query_radius": ep,
            "pair_statistical_radius": pair_radius,
            "single_query_voltage_centers_mV": [
                {"source": src, "relative_detuning_mV": chosen+offset}
                for d in ds for src, offset in [("lower",d),("lower",-d),("upper",d)]],
            "rehearsal": out, "experimental_barrier_cut_summary":existing,
            "experimental_barrier_cut_only": tests}


def jsonable(obj):
    return json.loads(json.dumps(obj))


def compare(a, b):
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a, list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    if a is None or isinstance(a, str):
        return a==b
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--source-zip",type=Path)
    parser.add_argument("--publisher-s4",type=Path)
    parser.add_argument("--publisher-s6",type=Path)
    args=parser.parse_args()
    cfg=load(HERE/"inputs.json")
    if args.source_zip:
        audit_archive(cfg,args.source_zip,[(4,args.publisher_s4),(6,args.publisher_s6)])
    elif args.publisher_s4 or args.publisher_s6:
        parser.error("publisher archives require --source-zip")
    result=jsonable(run(cfg,load(HERE/cfg["reuse_data"])))
    if args.check:
        assert compare(result,load(HERE/"results.json"))
        print("3803 conditional off-axis split count certificate reproduced")
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
