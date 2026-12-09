"""Test a gate displacement against the charged GaAs transverse energy profiles."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
GATES = np.arange(0, 121, 20)
SOURCE_INDICES = [0, 3, 4, 5, 6, 7, 8]
SOURCE_SHA = "67c4c33822ad1c0045f6ba43eb2bd90e6d2761288f43a0bb126816a727fa3f66"
NAMES = ["depth_difference_meV", "barrier_meV", "negative_min_nm", "positive_min_nm"]


def source_rows(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE_SHA
    groups = {}
    with ZipFile(path) as archive:
        for label, suffix in [("empty_eV", ""), ("charged_eV", "charge_imported_")]:
            profiles = []
            for i in SOURCE_INDICES:
                name = f"zenodo/fig4/data/potential/HBT9_d8_mid_{suffix}{i}.txt"
                with archive.open(name) as stream:
                    y, v = np.loadtxt(stream).T
                # Snap the nominal uniform coordinate to remove decimal export noise at y=0.
                expected = np.arange(-500.0, 500.1, 2.5)
                assert len(y) == len(expected) and np.max(abs(y-expected)) < 1e-8
                profiles.append(v[abs(expected) <= 220].tolist())
            groups[label] = profiles
    return groups


def stationary(y, v, i, refine):
    a, b, c = v[i-1:i+2]
    if not refine:
        return y[i], b
    shift = (a-c)/(2*(a+c-2*b))
    assert abs(shift) <= .500001
    return y[i]+shift*(y[i+1]-y[i]), b+(c-a)*shift/4


def geometry(y, v, refine=False):
    l = np.flatnonzero(y < 0)[np.argmin(v[y < 0])]
    r = np.flatnonzero(y > 0)[np.argmin(v[y > 0])]
    j = l + np.argmax(v[l:r+1])
    assert 0 < l < j < r < len(y)-1
    lx, uv_l = stationary(y, v, l, refine)
    rx, uv_r = stationary(y, v, r, refine)
    _, peak = stationary(y, v, j, refine)
    return np.array([uv_r-uv_l, peak-(uv_l+uv_r)/2, lx, rx])


def gate_curve(empty, d):
    if not 0 <= d <= 120:
        raise ValueError("Gate not bracketed")
    i = min(int(d//20), len(GATES)-2)
    fraction = (d-GATES[i]) / 20
    return empty[i]*(1-fraction)+empty[i+1]*fraction


def match(empty, y, target, refine):
    def depth(d):
        return geometry(y, gate_curve(empty, d), refine)[0]
    low, high = float(GATES[0]), float(GATES[-1])
    if not depth(low) <= target <= depth(high):
        return None
    # All negative-side candidate bottoms have a lower gate slope than all
    # positive-side candidates inside the preselected minima windows (see certificates).
    for _ in range(50):
        mid = (low+high)/2
        if depth(mid) < target:
            low = mid
        else:
            high = mid
    return (low+high)/2


def wells(y, v):
    minima = np.flatnonzero((v[1:-1]<v[:-2]) & (v[1:-1]<v[2:]))+1
    negative = minima[y[minima]<0]
    ridge = None
    if len(negative) >= 2:
        a,b = negative[-2:]
        ridge = float(max(v[a:b+1])-max(v[a], v[b]))
    return {"minimum_positions_nm": y[minima].tolist(), "secondary_prominence_meV": ridge}


def calculate_mode(y, empty, charged, refine):
    actual = [geometry(y, v, refine) for v in charged]
    matched = [match(empty, y, v[0], refine) for v in actual]
    first = next(i for i in range(1,len(GATES)) if matched[i] is not None)
    correction = matched[first]-GATES[first]
    rows = []
    for i, d in enumerate(GATES):
        row = {"gate_mV":int(d), "target":actual[i].tolist(), "depth_matched_gate_mV":matched[i],
               "empty_topology":wells(y, empty[i]), "charged_topology":wells(y, charged[i])}
        for key, equiv in [("fixed", d+correction), ("individual", matched[i])]:
            if equiv is None or not 0 <= equiv <= 120:
                row[key] = None
            else:
                forecast = geometry(y, gate_curve(empty,equiv), refine)
                row[key] = {"equivalent_gate_mV":equiv, "forecast":forecast.tolist(),
                            "prediction_minus_target":(forecast-actual[i]).tolist()}
        rows.append(row)
    return {"training_gate_mV":int(GATES[first]), "gate_shift_mV":correction,
            "held_out_after_training_mV":GATES[first+1:].tolist(), "rows":rows}


def certificates(y, empty):
    # Throughout each voltage segment a minimizer can only visit a node whose
    # smaller endpoint energy is <= the best uniform upper envelope in that rail.
    sep = []
    for a,b in zip(empty[:-1],empty[1:]):
        slopes=(b-a)/20
        windows=[]
        for sign in (-1,1):
            rail=y*sign>0
            upper=min(np.maximum(a[rail],b[rail]))
            windows.append(rail & (np.minimum(a,b)<=upper))
        sep.append(min(slopes[windows[1]])-max(slopes[windows[0]]))
    selected=(y>=-112.5) & (y<=-97.5)
    return {"min_depth_slope_meV_per_mV_by_interval":sep,
            "smallest_empty_increase_per_step_on_secondary_window_meV":np.diff(empty[:,selected],axis=1).min()}


def calculate(data):
    y=np.arange(-220,220.1,2.5)
    empty=np.asarray(data["empty_eV"])*1000
    charged=np.asarray(data["charged_eV"])*1000
    assert empty.shape == charged.shape == (7,len(y))
    cert=certificates(y,empty)
    assert min(cert["min_depth_slope_meV_per_mV_by_interval"])>0
    assert cert["smallest_empty_increase_per_step_on_secondary_window_meV"]>0
    return {"quantity_order":NAMES, "numerical_certificates":cert,
            "native_grid":calculate_mode(y,empty,charged,False),
            "five_nm_grid":calculate_mode(y[::2],empty[:,::2],charged[:,::2],False),
            "quadratic_stationary_points":calculate_mode(y,empty,charged,True)}


def close(actual, expected):
    if isinstance(actual,dict):
        return actual.keys()==expected.keys() and all(close(actual[k],expected[k]) for k in actual)
    if isinstance(actual,list):
        return len(actual)==len(expected) and all(close(a,b) for a,b in zip(actual,expected))
    if actual is None or isinstance(actual,str):
        return actual == expected
    return bool(np.isclose(actual,expected,rtol=1e-9,atol=1e-9))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source-zip",type=Path)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    if args.source_zip:
        assert cfg["tables"] == source_rows(args.source_zip)
    results=calculate(cfg["tables"])
    if args.check:
        assert close(results,json.loads((HERE/"results.json").read_text(encoding="utf8")))
        print("3804 transverse electrostatic gate and shape tests passed")
    else:
        (HERE/"results.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
