"""Test single-bar reversal using the ETH source table; velocities are in nm/s."""
import argparse
import json
import math
from pathlib import Path
import zipfile,xml.etree.ElementTree as ET, re
def sheets(path):
 with zipfile.ZipFile(path) as z:
  ss=[ ''.join(x.itertext()) for x in ET.fromstring(z.read('xl/sharedStrings.xml'))]
  tables=[]
  for name in sorted(s for s in z.namelist() if re.fullmatch(r'xl/worksheets/sheet\d+.xml',s)):
   data=[]
   for row in ET.fromstring(z.read(name)).findall('.//{*}sheetData/{*}row'):
    values={}
    for c in row.findall('{*}c'):
     v=c.find('{*}v')
     if v is not None:values[re.sub(r'[0-9]','',c.attrib['r'])]=ss[int(v.text)] if c.get('t')=='s' else float(v.text)
    if values:data.append(values)
   tables.append(data)
  return tables

ROOT = Path(__file__).resolve().parent
SOURCE_HASH = "2db795058b2e87e8c39b5e4ceda191e0415eb60fc413eb43736a51ff6b8243d3"

def extract(source):
    import hashlib
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_HASH:
        raise ValueError("Unexpected ETH Fig. 4 workbook")
    rows = []
    for harmonic, records in zip((2, 4), sheets(source), strict=True):
        for cells in records[1:]:
            rows.append(dict(harmonic=harmonic, date=cells["A"], direction=cells["B"],
                             distance_mm=round(cells["C"], 4), amplitude=cells["D"],
                             amplitude_std=cells["E"], expected_amplitude=cells["F"],
                             phase_deg=cells["H"], phase_std_deg=cells["I"],
                             expected_phase_deg=cells["J"]))
    return rows

def degrees_from_ratio(ratio):
    return math.degrees(math.acos(max(-1, min(1, ratio))))


def projected_holdout(opp, co, uncertainty_widths):
    # The phase origin is shared by both rows of one harmonic.
    angle = abs(opp["phase_deg"] - co["phase_deg"])
    pred = opp["amplitude"] * math.cos(math.radians(angle))
    actual = co["amplitude"]
    boxes = {}
    for width in uncertainty_widths:
        o, c = opp["amplitude"], co["amplitude"]
        do, dc = width*opp["amplitude_std"], width*co["amplitude_std"]
        da = width*(opp["phase_std_deg"]+co["phase_std_deg"])
        amin, amax = max(0, angle-da), angle+da
        assert 0 <= amin <= amax < 90 and c+dc < o-do
        min_pred = (o-do)*math.cos(math.radians(amax))
        max_pred = (o+do)*math.cos(math.radians(amin))
        implied_min = degrees_from_ratio((c+dc)/(o-do))
        implied_max = degrees_from_ratio((c-dc)/(o+do))
        boxes[str(width)] = {
            "predicted_interval": [min_pred, max_pred], "measured_interval": [c-dc, c+dc],
            "minimum_excess_over_measured": max(0,min_pred-c-dc,c-dc-max_pred),
            "additional_relative_phase_needed_at_least_deg": max(0,implied_min-amax,amin-implied_max)}
    theory = opp["expected_amplitude"] * math.cos(math.radians(
        opp["expected_phase_deg"]-co["expected_phase_deg"]))
    return {"distance_mm":co["distance_mm"], "harmonic":co["harmonic"],
            "direction_used":opp["direction"], "used_date":opp["date"], "held_date":co["date"],
            "actual":actual, "predicted":pred, "common_phase_difference_deg":angle,
            "required_phase_at_central_amplitudes_deg":degrees_from_ratio(actual/opp["amplitude"]),
            "excess_percent_of_held":100*(pred/actual-1),
            "finite_geometry_projection_minus_predicted_same_sense":theory-co["expected_amplitude"],
            "intervals":boxes}


def calculate(data):
    rows = data["measurements"]
    comparisons = []
    for co in rows:
        if co["direction"] != "CW-CW":
            continue
        for opp in rows:
            if (opp["direction"] != "CW-CW" and opp["harmonic"]==co["harmonic"]
                    and opp["distance_mm"]==co["distance_mm"]):
                comparisons.append(projected_holdout(opp, co, data["widths"]))
    assert len(comparisons)==4
    opposite = [r for r in rows if r["harmonic"]==2 and r["distance_mm"]==296.27]
    assert {r["direction"] for r in opposite}=={"CW-CCW","CCW-CW"}
    left,right=opposite
    delta_amp=abs(left["amplitude"]-right["amplitude"])
    phase_origin=(left["phase_deg"]+right["phase_deg"])/2
    result={"available_rows":len(rows),"matched_direction_transfers":comparisons,
            "both_bars_reversed_at_296p27mm":{
                "amplitude_difference":delta_amp,
                "sum_of_individual_amplitude_std":left["amplitude_std"]+right["amplitude_std"],
                "phase_origin_for_exact_opposite_phases_deg":phase_origin},
            "interpretation":"Reuses measured relative phase; the holdout is the co-rotating amplitude. Independent acquisition does not imply independent calibration errors."}
    assert comparisons[0]["intervals"]["2"]["minimum_excess_over_measured"] > 1.7
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--source-xlsx",type=Path)
    args=ap.parse_args()
    data=json.loads((ROOT/"inputs.json").read_text(encoding="utf8"))
    if args.source_xlsx:
        assert extract(args.source_xlsx)==data["measurements"]
    result=calculate(data)
    target=ROOT/"results.json"
    if args.check:
        saved=json.loads(target.read_text(encoding="utf8"))
        def rounded(v):
            if isinstance(v,float):return round(v,9)
            if isinstance(v,dict):return {k:rounded(x) for k,x in v.items()}
            if isinstance(v,list):return list(map(rounded,v))
            return v
        assert rounded(result)==rounded(saved)
    else:
        with target.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print("3835 verified 29 source rows and four matched-distance holdouts" if len(data["measurements"])==29 else f"3835 verified {len(data['measurements'])} rows and four holdouts")


if __name__=="__main__":
    main()
