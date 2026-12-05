"""Disjoint-frequency cross-validation on the original Hensgens ED4 workbook."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile


URL = "https://static-content.springer.com/esm/art%3A10.1038%2Fnature23022/MediaObjects/41586_2017_BFnature23022_MOESM9_ESM.xlsx"
SOURCE_SHA = "d34c835fc6e6c64e0243e683adfe211c6cc33cc372fba2184b658a45099a2b56"
# Drive GHz, one-based columns of both five-cell extrema. The last columns
# are the most negative/positive five-cell means inside the predicted windows.
FROZEN = [
    (36.5,145,230,-.4417,.3118),(36.,147,314,-.4385,.3271),
    (33.5,153,226,-.3176,.2562),(27.,170,286,-.3111,.3365),
    (24.,177,275,-.5967,.7181),(23.5,178,272,-.3553,.4591),
    (23.,179,270,-.5209,.4899),(21.5,184,266,-.3565,.4357),
    (20.5,187,262,-.5259,.6074),(19.,190,256,-.3129,.3814),
    (18.5,191,254,-.9920,.9474),
]
STEP = (.4701555381204513 + .3960081952448383)/496


def fitted(rows):
    training = [(f,left,right) for f,left,right,*_ in rows if f.is_integer()]
    x = [f*f for f,_,_ in training]
    y = [((r-l)/2)**2 for _,l,r in training]
    a = sum((i-mean(x))*(j-mean(y)) for i,j in zip(x,y))/sum((i-mean(x))**2 for i in x)
    b = mean(y) - a*mean(x)
    center = mean((l+r)/2 for _,l,r in training)
    return center,a,b


def extract(raw):
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("different source workbook")
    main = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    ids = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    with ZipFile(io.BytesIO(raw)) as archive:
        rels = {e.get("Id"):e.get("Target") for e in ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))}
        names = {e.get("name"):rels[e.get(ids+"id")] for e in
                 ET.fromstring(archive.read("xl/workbook.xml")).iter(main+"sheet")}
        def load(name):
            target = names[name]
            path = target.lstrip("/") if target.startswith("/") else "xl/"+target
            return [[float(c.findtext(main+"v")) for c in row.findall(main+"c")]
                    for row in ET.fromstring(archive.read(path)).iter(main+"row")]
        x, freq, matrix = load("A_xdata")[0], load("A_ydata"), load("A_zdata")
        assert len(x) == 497 and len(freq) == len(matrix) == 80
        assert max(abs(v-x[0]-i*STEP) for i,v in enumerate(x)) < 1e-8
        assert load("D_xPAT") == load("D_xPol") and len(load("D_xPAT")[0]) == 7
    filtered, smooth = [], {}
    for (f,), row in zip(freq, matrix):
        if f < 15:
            continue
        series = {j+3:sum(row[j:j+5])/5 for j in range(len(row)-4)}
        left, right = min(series,key=series.get), max(series,key=series.get)
        if series[left] <= -.30 and series[right] >= .30:
            filtered.append((f,left,right))
            smooth[f] = series
    center,a,b = fitted(filtered)
    out = []
    for f,left,right in filtered:
        width = math.sqrt(a*f*f+b)
        series = smooth[f]
        low = min(v for j,v in series.items() if abs(j-center+width)<=6)
        high = max(v for j,v in series.items() if abs(j-center-width)<=6)
        out.append((f,left,right,round(low,4),round(high,4)))
    assert out == FROZEN


def thermal_max(t, kt):
    # Difference between zero-temperature and Gibbs charge at the same detuning.
    a = 2*t/kt
    def derivative(y):
        return 1/(y*(y*y-1)) - a/(1+math.exp(-a*y))
    lo,hi = 1.,2.
    for _ in range(65):
        y = (lo+hi)/2
        if derivative(y)>0: lo = y
        else: hi = y
    excess = math.sqrt(1-1/y**2)/(1+math.exp(a*y))
    return {"kBT_microeV":kt,"best_abs_detuning_microeV":round(2*t*math.sqrt(y*y-1),7),
            "max_charge_difference_in_e":round(excess,11),
            "overlap_error_radius_each_curve_in_e":round(excess/2,11),
            "center_slope_relative_difference":round(1-math.tanh(t/kt),11)}


def calculation():
    c,a,b = fitted(FROZEN)
    gap = math.sqrt(-b/a)
    t = gap*4.135667696/2
    checks = []
    for f,l,r,vmin,vmax in FROZEN:
        if f.is_integer():
            continue
        half = math.sqrt(a*f*f+b)
        checks.append({"GHz":f,"global_extrema_columns":[l,r],
                       "observed_minus_predicted_grid_steps":[round(l-c+half,4),round(r-c-half,4)],
                       "in_window_negative_positive_amplitudes":[vmin,vmax]})
    errs = [v["observed_minus_predicted_grid_steps"] for v in checks]
    return {"workbook_sha256":SOURCE_SHA, "axis_columns":497, "drive_rows":80,
            "gate_range_15_through_40_GHz":51, "qualifying_rows":len(FROZEN),
            "training_GHz":[f for f,*_ in FROZEN if f.is_integer()],
            "native_detuning_grid_step":round(STEP,12),"fitted_center_column":round(c,8),
            "fitted_halfwidth_squared_slope_steps2_per_GHz2":round(a,8),
            "effective_gap_GHz":round(gap,8),"effective_abs_t_microeV":round(t,8),
            "heldout_rows":checks,"hits_left_both_of_six_within_six_steps":
                [sum(abs(l)<=6 for l,r in errs),sum(max(abs(l),abs(r))<=6 for l,r in errs)],
            "thermal_versus_ground_at_same_abs_t":thermal_max(t,6.5)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--verify-source",action="store_true",help="Read the original XLSX in memory")
    parser.add_argument("--xlsx",type=Path,help="Alternatively audit a local copy of the source XLSX")
    options = parser.parse_args()
    if options.xlsx:
        extract(options.xlsx.read_bytes())
    elif options.verify_source:
        with urlopen(Request(URL,headers={"User-Agent":"Mozilla/5.0"}),timeout=40) as stream:
            extract(stream.read())
    output = (json.dumps(calculation(),indent=2,ensure_ascii=False)+"\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if options.check:
        if path.read_bytes()!=output:
            raise SystemExit("independent results differ")
    else:
        path.write_bytes(output)
    print(hashlib.sha256(output).hexdigest()[:12])
