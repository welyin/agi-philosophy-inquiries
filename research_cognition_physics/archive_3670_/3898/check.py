"""Recompute same-sphere charge-reversal and SEM holdouts without rendering."""
import argparse
import bisect
import hashlib
import json
import math
import re
import statistics
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG_SHA = "b5a05fab94457e4826c6c9e4aea293147d1488f51ce695118d7d75bfaa5f8de0"


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def extract(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FIG_SHA:
        raise ValueError("Figure digest mismatch")
    header = re.search(rb"(?m)^4 0 obj\s*<< /Length 5 0 R\s*/Filter /FlateDecode\s*>>\s*stream\r?\n", raw)
    page = " ".join(zlib.decompress(raw[header.end():]).decode("ascii").split())
    boundaries = [float(x)+float(width)/2 for x,width in
                  re.findall(r"(\d+) 20\.477 (\d+) 165\.801 re W n",page)]
    if len(boundaries) != 12:
        raise ValueError("Expected 12 sphere dividers")
    ticks = [float(x) for x in re.findall(r"72\.023 ([\d.]+) m 67\.648 [\d.]+ l S Q",page)
             if float(x) < 187]
    assert ticks == [158.645,117.195,75.742,34.293]

    tokens = page.split()
    points = []
    for i,token in enumerate(tokens):
        if token == "rg":
            fill = tuple(map(float,tokens[i-3:i]))
        elif token == "RG":
            stroke = tuple(map(float,tokens[i-3:i]))
        elif token == "cm":
            curve_y = []
            identity = tokens[i-6:i] == ["1","0","0","1","0","0"]
        elif token == "c":
            curve_y.extend(map(float,[tokens[i-5],tokens[i-3],tokens[i-1]]))
        elif token == "B" and tokens[i-1] == "m" and curve_y:
            center_y = (min(curve_y)+max(curve_y))/2
            if 20.477 < center_y < 186.277:
                assert identity and abs(max(curve_y)-min(curve_y)-5.59)<0.03
                center_x = float(tokens[i-3])
                assert stroke in ((0,0,0),(1,0,0)) and fill in ((0,0,0),(1,0,0),(1,1,1))
                points.append([1+bisect.bisect(boundaries,center_x),
                               "+" if stroke==(1,0,0) else "-",
                               "low_vac" if fill==(1,1,1) else "high_vac",
                               center_x,round(center_y,5)])
    assert len(points)==37 and len(set(p[0] for p in points))==13
    return points


def run(data):
    def mass(y):
        return 78+(158.645-y)*9/(158.645-34.293)

    groups = {}
    for bead,sign,pressure,x,y in data["figure_points"]:
        key = (sign,pressure)
        row = groups.setdefault(bead,{})
        assert key not in row
        row[key] = mass(y)
    flips, pressure = [], []
    for bead,row in groups.items():
        minus = row["-","high_vac"]
        if ("+","high_vac") in row:
            plus = row["+","high_vac"]
            flips.append([bead,round(minus,5),round(plus,5),round(plus-minus,5)])
        if ("-","low_vac") in row:
            pressure.append([bead,round(minus-row["-","low_vac"],5)])
    ds = [a[-1] for a in flips]
    g = data["g_m_s2"]
    force_per_pg = g*1e-15
    scale = force_per_pg/(2*data["typical_abs_charge_e"]*data["e_C"])
    assert len(ds)==12 and len(pressure)==12
    sem = []
    ref,*held = data["table_I"]
    mr,sr,rr,er = ref["mass_pg"],ref["mass_stat_pg"],ref["r_um"],ref["r_sigma_um"]
    for target in held:
        r,m = target["r_um"],target["mass_pg"]
        pred = mr*(r/rr)**3
        relative_uncert = math.hypot(sr/mr, target["mass_stat_pg"]/m,
                                     3*er/rr,3*target["r_sigma_um"]/r)
        sem.append({"table_label":target["id"],"predicted_pg":round(pred,6),
                    "observed_pg":m,"observed_minus_predicted_pg":round(m-pred,6),
                    "constant_mass_residual_pg":round(m-mr,6),
                    "predicted_weight_fN":round(pred*g,5),"observed_weight_fN":round(m*g,5),
                    "conditional_relative_sigma_log_ratio":round(relative_uncert,6)})
    return {"charge_flip_rows_sphere_negative_positive_delta_pg":flips,
            "charge_flip":{"n":len(ds),"mean_delta_pg":round(statistics.mean(ds),6),
                           "median_delta_pg":round(statistics.median(ds),6),
                           "rms_delta_pg":round(math.sqrt(statistics.mean(x*x for x in ds)),6),
                           "range_delta_pg":[min(ds),max(ds)],
                           "max_abs_weight_difference_fN":round(max(map(abs,ds))*g,6),
                           "equivalent_field_from_mean_under_symmetric_20e_V_m":round(-scale*statistics.mean(ds),4)},
            "negative_charge_change_from_low_to_high_vacuum_pg":pressure,
            "mean_pressure_contrast_pg":round(statistics.mean(p[1] for p in pressure),6),
            "calibrator_density_g_cm3":round(mr/(4*math.pi*rr**3/3),6),
            "independent_radius_holdouts":sem}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", type=Path)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = load("inputs.json")
    if args.extract and extract(args.extract) != data["figure_points"]:
        raise ValueError("Source reconstruction differs")
    result = run(data)
    if args.check:
        if result != load("results.json"):
            raise ValueError("Stored results differ")
        print("3898 OK")
    else:
        print(json.dumps(result, indent=2))


if __name__=="__main__":
    main()
