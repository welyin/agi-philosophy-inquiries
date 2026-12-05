"""Reproduce the archived dot spectra/polarization comparisons without reading plot pixels."""
import argparse
from hashlib import sha256
import io
import json
from math import hypot, sqrt, tanh
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET
import zipfile


HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "inputs.json").read_bytes())


def r(x):
    return round(x, 12)


def panel_d():
    estimates = []
    bands = []
    for xp, pat, ep, xs, raw_pol, es in DATA["d_rows"]:
        assert xp == xs
        p, u, q, v = float(pat), float(ep), abs(float(raw_pol)), float(es)
        assert min(p-u, q-v) > 0
        bands.append(((q-v)/(p+u), (q+v)/(p-u)))
        estimates.append({
            "x_source": float(xp), "pat": p, "pat_fit_error": u,
            "pol_signed": float(raw_pol), "pol_magnitude": q, "pol_fit_error": v,
            "pol_minus_pat_magnitude_ueV": r(q-p),
            "absolute_difference_over_mean": r(2*abs(q-p)/(q+p)),
            "one_printed_error_gain_box": list(map(r,bands[-1]))})
    cut = DATA["protocol"]["d_train_count"]
    train = estimates[:cut]
    gain = mean(row["pol_magnitude"]/row["pat"] for row in train)
    def intersection(boxes):
        return [max(lo for lo,_ in boxes), min(hi for _,hi in boxes)]
    gain_box = intersection(bands[:cut])
    assert gain_box[0] <= gain <= gain_box[1]
    held = []
    for item in estimates[cut:]:
        p, u = item["pat"], item["pat_fit_error"]
        q, v = item["pol_magnitude"], item["pol_fit_error"]
        target = gain*p
        pred_box = [gain_box[0]*(p-u),gain_box[1]*(p+u)]
        held.append({"x_source":item["x_source"],"prediction":r(target),
                     "observed":q,"observed_minus_prediction":r(q-target),
                     "model_input_box": list(map(r,pred_box)),
                     "intersection_with_observation_box":list(map(r,
                         [max(pred_box[0],q-v),min(pred_box[1],q+v)]))})
        assert held[-1]["intersection_with_observation_box"][0] <= held[-1]["intersection_with_observation_box"][1]
    all_box = intersection(bands)
    assert all_box[0] <= 1 <= all_box[1]
    return {"rows":estimates,"training_gain":r(gain),"training_box":list(map(r,gain_box)),
            "last_three_held_from_gain":held,"all_seven_box":list(map(r,all_box))}


def panel_b():
    rows = DATA["bc_rows"]
    left, right = rows[:len(rows)//2], rows[len(rows)//2:][::-1]
    x = [l[0] for l in left]
    assert x == sorted(x) and all(l[0]==b[0] for l,b in zip(left,right))
    diffs = [l[1]-b[1] for l,b in zip(left,right)]
    tail_count,mid_count = (DATA["protocol"][key] for key in ("b_end_count_each","b_middle_count"))
    tails = list(range(tail_count))+list(range(len(x)-tail_count,len(x)))
    mid = sorted(sorted(range(len(x)),key=lambda i: abs(x[i]))[:mid_count])
    assert not (set(tails) & set(mid))
    def stats(ids):
        entries = [diffs[i] for i in ids]
        return {"count":len(entries),"mean":r(mean(entries)),"min":r(min(entries)),
                "max":r(max(entries)),"rms":r(sqrt(mean(e*e for e in entries)))}
    tail_mean, mid_mean = mean(diffs[i] for i in tails), mean(diffs[i] for i in mid)
    return {"ordered_pairs":len(x),"two_outer_training_windows":stats(tails),
            "middle_heldout":stats(mid),"middle_detuning_meV":[r(x[min(mid)]),r(x[max(mid)])],
            "middle_source_rows_first_leg":[min(mid)+1,max(mid)+1],
            "middle_minus_outer_calibrated_offset":r(mid_mean-tail_mean),
            "entire_scan":stats(range(len(x))),
            "sharp_uniform_per_read_error_even_allowing_common_leg_offset":
                r((max(diffs)-min(diffs))/4)}


def panel_c():
    curves = []
    temp = DATA["article_kBT_effective_ueV"]/1000
    for col in range(2,len(DATA["bc_columns"]),2):
        vals=[(row[col],row[col+1]) for row in DATA["bc_rows"]]
        x,y=vals[0]
        tunnel=abs(x)*sqrt(y*(1-y))/abs(2*y-1)
        def check_temp(kbt):
            def error(x,y):
                gap = hypot(x,2*tunnel)
                thermal = tanh(gap/(2*kbt)) if kbt else 1.
                return abs(.5*(1+x/gap*thermal)-y)
            # First row supplied t. Out-of-fit includes the remaining rows,
            # including a mirrored return; there are not 997 independent trials.
            return max(error(x,y) for x,y in vals[1:])
        sheet=DATA["bc_columns"][col+1]
        printed,halfwidth=DATA["printed_C_legend_t_GHz_by_sheet"][sheet]
        planck=DATA["planck_ueV_per_GHz"]
        scale_box=[(printed-halfwidth)*planck/(1000*tunnel),(printed+halfwidth)*planck/(1000*tunnel)]
        curves.append({"sheet":sheet,"t_from_first_point_if_full_detuning_ueV":r(1000*tunnel),
                       "t_if_table_is_half_detuning_ueV":r(2000*tunnel),
                       "figure_legend_t_ueV":r(planck*printed),"legend_to_shape_scale_box":list(map(r,scale_box)),
                       "held_rows":len(vals)-1,"peak_abs_error_zeroT":float(format(check_temp(0),".5g")),
                       "peak_abs_error_at_published_kBT":float(format(check_temp(temp),".5g")),
                       "peak_abs_error_at_kBT_if_x_is_half_detuning":float(format(check_temp(temp/2),".5g")),
                       "max_return_charge_difference":float(format(max(abs(a[1]-b[1]) for a,b in zip(vals,vals[::-1])),".5g"))})
        assert curves[-1]["peak_abs_error_zeroT"] < 4e-14
    scale_intersection=[max(c["legend_to_shape_scale_box"][0] for c in curves),
                        min(c["legend_to_shape_scale_box"][1] for c in curves)]
    assert scale_intersection[0] <= 1 <= scale_intersection[1] < 2
    return {"three_curves":curves,"all_legend_boxes_scale_intersection":scale_intersection}


def verify_workbook(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != DATA["source_workbook_sha256"]:
        raise ValueError("Publisher workbook does not match the declared version")
    names = DATA["d_columns"]+DATA["bc_columns"]
    columns = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as book:
        defs = ET.fromstring(book.read("xl/workbook.xml"))
        rel = {x.get("Id"):x.get("Target") for x in ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))}
        for sheet in defs.findall(".//{*}sheet"):
            name=sheet.get("name")
            if name in names:
                sheet_id=next(value for key,value in sheet.attrib.items() if key.endswith("}id"))
                xml=ET.fromstring(book.read("xl/"+rel[sheet_id]))
                columns[name]=[v.text for v in xml.findall(".//{*}row/{*}c/{*}v")]
    assert DATA["d_rows"] == [list(row) for row in zip(*(columns[name] for name in DATA["d_columns"]))]
    assert DATA["bc_rows"] == [list(map(float,row)) for row in zip(*(columns[name] for name in DATA["bc_columns"]))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--workbook",type=Path)
    options=parser.parse_args()
    if options.workbook:
        verify_workbook(options.workbook)
    result={"d_fit_comparison":panel_d(),"b_paired_scan":panel_b(),"c_function_audit":panel_c()}
    blob=(json.dumps(result,indent=2)+"\n").encode()
    path=HERE/"results.json"
    if options.check:
        if blob != path.read_bytes():
            raise SystemExit("2265 result mismatch")
    else:
        path.write_bytes(blob)
    print("2265",sha256(blob).hexdigest()[:12])
