"""Round 3745. Runs without dependencies; optional source recheck reads OOXML."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
XLS_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def check_source(path, inputs):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == inputs["sha256"]
    with ZipFile(path) as archive:
        book = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        tabs = book.findall("s:sheets/s:sheet", XLS_NS)
        for number, tab in enumerate(tabs, 1):
            sheet = ElementTree.fromstring(archive.read(f"xl/worksheets/sheet{number}.xml"))
            rows = sheet.findall("s:sheetData/s:row", XLS_NS)
            numeric = [[float(cell.find("s:v", XLS_NS).text) for cell in row]
                       for row in rows[1:]]
            hits = [r for r in numeric if r[0] == 0]
            assert hits == [inputs["same_repetition"][tab.attrib["name"]]]


def gram_bound(a, b):
    return max(0.0, math.sqrt(a * b) - math.sqrt((1 - a) * (1 - b))) ** 2


def visibility_floor(v):
    return 2 * v / (1 - v * v)


def analyse(counts, arm):
    i = 1 if arm == "A" else 3
    par, epar = counts["FigS7a"][i:i + 2]
    ort, eort = counts["FigS7b"][i:i + 2]
    diff = ort - par
    v = diff / ort
    common_width_floor = max(0.0, (diff - .5) / (epar + eort))
    out = {"parallel":par, "perpendicular":ort, "ordinary_dip":v,
           "parallel_fraction_of_sum":par/(par+ort), "difference_over_sum":diff/(par+ort),
           "ratio_only_q_floor_at_centres":visibility_floor(v),
           "centre_absolute_difference":diff,
           "widths_to_clear_half_bound_only":common_width_floor}
    low_ort, high_par = ort - eort, par + epar
    d = low_ort - high_par
    a = low_ort - 1
    out["one_box_ratio_only_q_floor"] = visibility_floor(d / low_ort)
    if arm == "A":
        b = 1 - high_par
        # For D>=a+b and D<=2(1-t)*sqrt(a), t<=1-(a+b)/(2 sqrt(a))<1/2.
        # The q floor on this branch increases with a when sqrt(a)>b.
        assert b > .25 and math.sqrt(a) > b
        t = 1 - d / (2 * math.sqrt(a))
        assert math.sqrt(a) < t < .5
        absolute_floor = 2*a/(2*math.sqrt(a)-a-b)
    else:
        t = .5
        absolute_floor = 2*d
        p = a / t**2
        assert absolute_floor**2 < p < 1
    # Feasible finite-dimensional witness for all four marginal boxes:
    # pure Gaussian thermal mode with squared overlap q with the WCS.
    share = math.sqrt(a)
    q = d / (2 * share * (1-share))
    assert 0 <= q <= 1
    assert abs(1+share**2-low_ort) < 1e-12
    assert abs(1+share**2-2*share*(1-share)*q-high_par) < 1e-12
    out.update({"one_box_absolute_q_floor_or_infimum":absolute_floor,
                "one_box_absolute_floor_share":t,
                "one_box_pure_witness":{"thermal_share":share,"q":q,"p":1}})
    return out


def calculation(inputs):
    out = {arm:analyse(inputs["same_repetition"],arm) for arm in ("A","B")}
    for key, field in [("centre_ratios_only", "ratio_only_q_floor_at_centres"),
                       ("one_box_ratios_only", "one_box_ratio_only_q_floor"),
                       ("one_box_absolute_also", "one_box_absolute_q_floor_or_infimum")]:
        out[key+"_write_AB_HOM_lower"] = gram_bound(out["A"][field], out["B"][field])
    m = inputs["constructed_read_coherence"]
    theta = math.acos(m)
    # The vectors are amplitudes on two even, non-overlapping temporal regions.
    plus = [cmath.exp(1j * sign * theta/2)/math.sqrt(2) for sign in (1,-1)]
    minus = [z.conjugate() for z in plus]
    overlap = sum(a.conjugate()*b for a,b in zip(plus,minus))
    assert abs(overlap - m) < 1e-12
    out["two_read_models"] = {"same_integrated_polarization_coherence":m,
                              "read_pair_HOM":[1,abs(overlap)**2],
                              "relative_phase_separation_rad":2*theta,
                              "read_stage_shift_MHz":inputs["frequency_difference_MHz"],
                              "write_stage_shift_MHz":-inputs["frequency_difference_MHz"],
                              "free_mechanical_cycles_at_read":inputs["frequency_difference_MHz"]*
                              inputs["write_read_spacing_ns"] / 1000}
    return out


def rounded(x):
    if isinstance(x, dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return float(f"{x:.12g}") if isinstance(x, float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source-xlsx", type=Path)
    args = parser.parse_args()
    inputs = json.loads((ROOT/"independent_inputs.json").read_text(encoding="utf-8"))
    if args.source_xlsx:
        check_source(args.source_xlsx, inputs)
    result = rounded(calculation(inputs))
    target = ROOT / "independent_results.json"
    if args.check:
        assert result == json.loads(target.read_text(encoding="utf-8"))
        print("3745 independent: OK")
    else:
        target.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
