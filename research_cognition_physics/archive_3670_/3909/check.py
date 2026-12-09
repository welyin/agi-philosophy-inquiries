"""Reconstruct Asenbaum et al. Fig. 4 from author vector coordinates; no rendering."""
import argparse
import hashlib
import io
import json
import math
import tarfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
FIGURE_SHA = "ac74f57cbe3afd39c8625d49cad5533a2b9261c45e0e6a35b98729ac1b6d7419"
BLUE = (0., 0., .6667)


def interpolate(knots, x):
    knots = sorted(knots)
    for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
        if x0-0.002 <= x <= x1+0.002:
            return y0+(y1-y0)*(x-x0)/(x1-x0)
    raise ValueError(f"abscissa {x} outside published curve")


def screen_extract(source):
    import pdfplumber  # optional source check, both ordinary numeric runs are stdlib

    with tarfile.open(source, "r:*") as bundle:
        data = bundle.extractfile("fig4v3.pdf").read()
    assert hashlib.sha256(data).hexdigest() == FIGURE_SHA
    with pdfplumber.open(io.BytesIO(data)) as doc:
        p = doc.pages[0]
        assert not p.images
        trace = {}
        for panel in ("a", "c"):
            above = panel == "a"
            markers = sorted((i for i in p.curves if i["fill"] and i["non_stroking_color"] == BLUE
                              and i["width"] > 12 and (i["top"]<300)==above and i["width"]<14),
                             key=lambda i: i["x0"])
            curves = [i for i in p.curves if not i["fill"] and i["width"]>500
                      and (i["top"]<300)==above]
            if above:
                full = next(i for i in curves if i["stroking_color"]==(0.,0.,0.))
                # Axes of the original PDF in points, x from left, y from top.
                x_ref, x_step, zero, y_step = 84.2632, 792.0, 168.1740, 122.3711
            else:
                full = next(i for i in curves if i["stroking_color"]==(0.,0.,0.) and len(i["path"])==7)
                x_ref, x_step, zero, y_step = 71.0135, (689.3955-71.0135)/30, 715.1603, (715.1603-401.578)/.5
            mid = next(i for i in curves if i["stroking_color"]==(1.,0.,0.))
            def vertices(shape):
                assert all(s[0] in ("m","l") for s in shape["path"])
                return [s[-1] for s in shape["path"]]
            result = []
            for m in markers:
                xc = (m["x0"]+m["x1"])/2
                bar = next(l for l in p.lines if l["stroking_color"]==BLUE and l["height"]>3
                           and l["width"]<0.001 and abs(l["x0"]-xc)<.01)
                x = bar["x0"]
                y = (bar["top"]+bar["bottom"])/2
                assert abs(y-(m["top"]+m["bottom"])/2)<.01
                pos = (8+(x-x_ref)/x_step) if above else (x-x_ref)/x_step
                row = {"height_m" if above else "n": round(pos, 3) if above else round(pos),
                       "phase": round((zero-y)/y_step, 7),
                       "bar": round(bar["height"]/(2*y_step), 7),
                       "full": round((zero-interpolate(vertices(full),x))/y_step, 7),
                       "mid": round((zero-interpolate(vertices(mid),x))/y_step, 7)}
                result.append(row)
            trace[panel] = result
        assert len(trace["a"])==14 and [v["n"] for v in trace["c"]]==[6,10,16,20,30]
        return trace


def check_row(row, ref, ratio):
    prediction = ratio*ref["phase"]
    diff = row["phase"]-prediction
    rect = row["bar"]+abs(ratio)*ref["bar"]
    return {"prediction": prediction, "observed": row["phase"], "observed_minus_prediction": diff,
            "bar_if_independent": math.hypot(row["bar"],ratio*ref["bar"]),
            "one_bar_rectangle": rect, "min_common_bar_multiplier": abs(diff)/rect}


def minimax(rows):
    # Does one positive multiplicative scale fit all printed bars simultaneously?
    def overlap(k):
        low, high = 0., math.inf
        for f, y, e in rows:
            if f == 0:
                if abs(y)>k*e:
                    return False
                continue
            interval = sorted(((y-k*e)/f, (y+k*e)/f))
            low, high = max(low,interval[0]), min(high,interval[1])
        return low<=high

    lo, hi = 0., 100.
    assert overlap(hi)
    for _ in range(80):
        mid = (lo+hi)/2
        if overlap(mid):
            hi = mid
        else:
            lo = mid
    return hi


def evaluate(d):
    a, c = d["source_rows"]["a"], d["source_rows"]["c"]
    ref = next(row for row in c if row["n"]==10)
    common_gain = ref["phase"]/ref["full"]
    release = {str(row["n"]): {
        "full": check_row(row, ref, row["full"]/ref["full"]),
        "no_recoil": check_row(row, ref, row["n"]/ref["n"]),
        "mid": check_row(row, ref, row["mid"]/ref["mid"])}
        for row in c if row!=ref}
    heights = [{"height_m": row["height_m"], **check_row(row,ref,row["full"]/ref["full"])}
               for row in a]
    joint = [(row["full"],row["phase"],row["bar"]) for row in a+c]
    lin = [(row["n"],row["phase"],row["bar"]) for row in c]
    recoil = [(row["full"],row["phase"],row["bar"]) for row in c]
    worst = max(heights, key=lambda row: row["min_common_bar_multiplier"])
    assert release["30"]["full"]["min_common_bar_multiplier"]<.1
    assert release["30"]["no_recoil"]["min_common_bar_multiplier"]>1.5
    return {"gain_from_10": common_gain, "gain_one_bar":ref["bar"]/abs(ref["full"]),
            "recoil_holdouts":release, "height_holdouts":heights,
            "worst_height_rectangle": worst,
            "min_bar_scale_joint_all19_full_one_G": minimax(joint),
            "min_bar_scale_c5_full_one_G":minimax(recoil),
            "min_bar_scale_c5_linear_one_G":minimax(lin),
            "all_height_signs_match":all((r["observed"]>0)==(r["prediction"]>0) for r in heights)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--source",type=Path)
    args = parser.parse_args()
    d = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    if args.source:
        assert screen_extract(args.source)==d["source_rows"]
    result = evaluate(d)
    path = HERE/"results.json"
    if args.check:
        assert result==json.loads(path.read_text(encoding="utf-8"))
        print("3909 checked")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
